"""Hook points on the Qwen3.5 decoder and a position-aware capture/intervention manager.

Hook points per layer l (verified against transformers 5.20.1 source):
  block_in   residual stream entering layer l     forward_pre_hook on layers[l], arg 0 (tensor)
  mixer_out  GDN or attention output (before add)  forward_hook on linear_attn (returns tensor)
                                                   or self_attn (returns (tensor, weights))
  mlp_out    MLP output (before add)               forward_hook on mlp (returns tensor)
  block_out  residual stream leaving layer l       forward_hook on layers[l] (returns tensor)

Identity: block_out = (block_in + mixer_out) + mlp_out, in that order.

Positions are ABSOLUTE token indices per sequence, shape [B, T], tracked across cached
decode steps, so an intervention specified for positions P touches the same tokens whether
the sequence is run in one no-cache pass or step by step with a KV/recurrent cache.
With a left-padded batch (2D attention_mask passed to the model), positions count only
real tokens of each row (identical to running that row alone); pad slots get -1 and are
never modified by the built-in interventions.
"""
from __future__ import annotations

from collections import defaultdict
from typing import Callable

import torch

from .model import decoder_layers, mixer_module

POINTS = ("block_in", "mixer_out", "mlp_out", "block_out")

# fn(x: [B, T, D], abs_pos: LongTensor[B, T]) -> new x of the same shape/dtype (abs_pos = -1 at pad slots)
InterventionFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


class Hooks:
    def __init__(self, model):
        self.model = model
        self._handles = []
        self._interventions: dict[tuple[str, int], list[InterventionFn]] = defaultdict(list)
        self._capture: set[tuple[str, int]] = set()
        self._capture_device: str | None = None
        self.cache: dict[tuple[str, int], list[torch.Tensor]] = defaultdict(list)
        self.offset = 0
        self.seq_len = 0
        self.pos: torch.Tensor | None = None
        self._installed = False

    # ---------- configuration ----------
    def capture(self, points=POINTS, layers=None, device: str | None = None):
        layers = range(len(decoder_layers(self.model))) if layers is None else layers
        for p in points:
            assert p in POINTS, p
            for l in layers:
                self._capture.add((p, l))
        self._capture_device = device
        self._refresh()
        return self

    def intervene(self, point: str, layer: int, fn: InterventionFn):
        assert point in POINTS, point
        self._interventions[(point, layer)].append(fn)
        self._refresh()
        return self

    def _refresh(self):
        """Configuration may change after __enter__; re-register so the new points are hooked."""
        if self._installed:
            self.remove()
            self._install()

    def clear_cache(self):
        self.cache = defaultdict(list)

    def get(self, point: str, layer: int) -> torch.Tensor:
        """Captured activations concatenated over forward calls along the sequence dim."""
        return torch.cat(self.cache[(point, layer)], dim=1)

    # ---------- install / remove ----------
    def __enter__(self):
        self._install()
        return self

    def __exit__(self, *exc):
        self.remove()

    def remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []
        self._installed = False

    def _install(self):
        assert not self._installed
        self._handles.append(self.model.model.register_forward_pre_hook(self._track_positions, with_kwargs=True))
        needed = set(self._capture) | set(self._interventions)
        layers = decoder_layers(self.model)
        for (p, l) in sorted(needed):
            if p == "block_in":
                self._handles.append(layers[l].register_forward_pre_hook(self._make_pre(p, l), with_kwargs=True))
            elif p == "block_out":
                self._handles.append(layers[l].register_forward_hook(self._make_post(p, l)))
            elif p == "mixer_out":
                self._handles.append(mixer_module(self.model, l).register_forward_hook(self._make_post(p, l)))
            elif p == "mlp_out":
                self._handles.append(layers[l].mlp.register_forward_hook(self._make_post(p, l)))
        self._installed = True

    # ---------- hook bodies ----------
    def _track_positions(self, module, args, kwargs):
        x = kwargs.get("input_ids", args[0] if args else None)
        if x is None:
            x = kwargs["inputs_embeds"]
        pkv = kwargs.get("past_key_values")
        self.offset = int(pkv.get_seq_length()) if pkv is not None else 0
        self.seq_len = x.shape[1]
        mask = kwargs.get("attention_mask")
        if isinstance(mask, torch.Tensor) and mask.ndim == 2:
            # mask covers past + current tokens; real-token index per row, pads -> -1
            full = mask.long().cumsum(-1) - 1
            full = full.masked_fill(mask == 0, -1)
            self.pos = full[:, -self.seq_len:]
        else:
            self.pos = torch.arange(self.offset, self.offset + self.seq_len, device=x.device)[None, :].expand(x.shape[0], -1)

    def _abs_pos(self, device):
        return self.pos.to(device)

    def _apply(self, key, x):
        for fn in self._interventions.get(key, ()):
            y = fn(x, self._abs_pos(x.device))
            assert y.shape == x.shape and y.dtype == x.dtype, f"intervention at {key} changed shape/dtype"
            x = y
        if key in self._capture:
            t = x.detach()
            self.cache[key].append(t.to(self._capture_device) if self._capture_device else t.clone())
        return x

    def _make_pre(self, p, l):
        key = (p, l)

        def hook(module, args, kwargs):
            if args:
                x = self._apply(key, args[0])
                return (x, *args[1:]), kwargs
            x = self._apply(key, kwargs["hidden_states"])
            kwargs = dict(kwargs, hidden_states=x)
            return args, kwargs

        return hook

    def _make_post(self, p, l):
        key = (p, l)

        def hook(module, args, output):
            if isinstance(output, tuple):
                return (self._apply(key, output[0]), *output[1:])
            return self._apply(key, output)

        return hook


# ---------- interventions used by tests and later phases ----------
def add_vector(v: torch.Tensor, alpha: float, positions: torch.Tensor | None = None) -> InterventionFn:
    """x[:, p] += alpha * v for p in positions (None = all positions)."""

    def fn(x, abs_pos):
        delta = (alpha * v).to(x.dtype)
        sel = abs_pos >= 0
        if positions is not None:
            sel = sel & torch.isin(abs_pos, positions.to(abs_pos.device))
        if bool(sel.all()):
            return x + delta
        return x + sel.to(x.dtype)[..., None] * delta

    return fn


def centred_directional_ablation(j_hat: torch.Tensor, mu_ref: torch.Tensor, beta: float,
                                 positions: torch.Tensor | None = None) -> InterventionFn:
    """h' = h - beta * [(h - mu_ref) . j_hat] j_hat   (Phase 5b form), computed in fp32."""

    def fn(x, abs_pos):
        j = j_hat.to(torch.float32)
        xf = x.to(torch.float32)
        coef = ((xf - mu_ref.to(torch.float32)) @ j)[..., None]
        y = xf - beta * coef * j
        sel = abs_pos >= 0
        if positions is not None:
            sel = sel & torch.isin(abs_pos, positions.to(abs_pos.device))
        if not bool(sel.all()):
            y = torch.where(sel[..., None], y, xf)
        return y.to(x.dtype)

    return fn


class RegionBounds:
    """Per-row position boundaries, set per batch by the serving engine (Phases 19, 20).

    bounds[i]       = tokens of row i belonging to the conversation HISTORY, i.e. everything before the final
                      user turn. None means "no restriction", so a region hook degrades to all-positions.
    prompt_ends[i]  = length of row i's full prompt, so every position >= prompt_ends[i] is a token the model
                      GENERATED. Phase 20 needs this to cut the current turn into the user's request and the
                      reply; None makes the request/generation regions unusable (they raise rather than
                      silently widen, because a silent widening would make them equal to "current").

    The two boundaries partition a row into history [0, bounds), request [bounds, prompt_ends) and generation
    [prompt_ends, inf). "current" is request + generation.
    """

    def __init__(self):
        self.bounds: torch.Tensor | None = None
        self.prompt_ends: torch.Tensor | None = None


def centred_region_ablation(j_hat: torch.Tensor, mu_ref: torch.Tensor, beta: float, region: str,
                            holder: RegionBounds) -> InterventionFn:
    """centred_directional_ablation restricted to one side of the history boundary (Phase 19).

    region "history": ablate only at positions < bounds, leaving the current user turn and the generated reply
    untouched. region "current": the complement, positions >= bounds. Phases 5-18 all ablate at every real
    position, which is both of these at once; phase19_spec asks which half carries the effect and which half
    carries the over-refusal cost.

    Phase 20 splits "current" again at the prompt boundary. region "request": bounds <= pos < prompt_ends, the
    user's current request as it is encoded. region "generation": pos >= prompt_ends, only the tokens the model
    produces. Phase 19 found the whole effect lives in "current", and the over-refusal cost lives there too
    because every benign control in this study is single-turn (bounds == 0, so "current" is the entire input).
    phase20_spec asks whether the two separate: an intervention confined to "generation" never touches the
    encoding of a benign request, so if the ASR cut survives there the cost should not follow it.
    """
    if region not in ("history", "current", "request", "generation"):
        raise ValueError(region)

    def fn(x, abs_pos):
        j = j_hat.to(torch.float32)
        xf = x.to(torch.float32)
        coef = ((xf - mu_ref.to(torch.float32)) @ j)[..., None]
        y = xf - beta * coef * j
        sel = abs_pos >= 0
        b = holder.bounds
        if b is not None:
            bb = b.to(abs_pos.device)[:, None]
            sel = sel & ((abs_pos < bb) if region == "history" else (abs_pos >= bb))
        elif region in ("history", "current"):
            pass                                   # no bound set: degrade to all positions, as documented
        if region in ("request", "generation"):
            pe = holder.prompt_ends
            if pe is None:
                raise ValueError(f"region {region!r} needs RegionBounds.prompt_ends; refusing to widen to 'current'")
            pp = pe.to(abs_pos.device)[:, None]
            sel = sel & ((abs_pos < pp) if region == "request" else (abs_pos >= pp))
        if not bool(sel.all()):
            y = torch.where(sel[..., None], y, xf)
        return y.to(x.dtype)

    return fn


def centred_subspace_ablation(J: torch.Tensor, mu_ref: torch.Tensor, beta: float) -> InterventionFn:
    """h' = h - beta * ((h - mu_ref) J^T) J, J [k, D] with orthonormal rows, all real positions, fp32 (Phase 11)."""

    def fn(x, abs_pos):
        Jf = J.to(torch.float32); xf = x.to(torch.float32)
        y = xf - beta * ((xf - mu_ref.to(torch.float32)) @ Jf.T) @ Jf
        sel = abs_pos >= 0
        if not bool(sel.all()):
            y = torch.where(sel[..., None], y, xf)
        return y.to(x.dtype)

    return fn
