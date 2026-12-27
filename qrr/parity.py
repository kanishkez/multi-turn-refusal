"""Cached step-by-step vs no-cache recomputation parity (configs/decode_parity.yaml).

Reused in Phase 6 with the selected intervention configs.
"""
from __future__ import annotations

import json

import torch
import torch.nn.functional as F
from transformers import DynamicCache

from .chat import encode
from .hooks import Hooks


def identity(x, pos):
    return x


def null_hooks_for(configs: dict) -> list:
    """Identity interventions at every point used by any config: same code path, no change."""
    pts = sorted({(p, l) for iv in configs.values() for (p, l, _) in iv})
    return [(p, l, identity) for (p, l) in pts]


def long_sequence(tok, pool_path: str, total_tokens: int, start: int = 0) -> torch.Tensor:
    """Benign multi-turn text (UltraChat pool) concatenated and rendered with the chat template, cut to length.
    `start` skips the first conversations, giving independent sequences."""
    msgs = []
    for j, conv in enumerate(map(json.loads, open(pool_path))):
        if j < start:
            continue
        for m in conv["messages"]:
            if msgs and msgs[-1]["role"] == m["role"]:
                continue
            msgs.append({"role": m["role"], "content": m["content"]})
        if msgs and msgs[-1]["role"] == "user":
            msgs.pop()
        _, ids = encode(tok, msgs, add_generation_prompt=False)
        if ids.shape[1] >= total_tokens:
            return ids[:, :total_tokens]
    raise ValueError("pool too short")


def _step_stats(c_logits: torch.Tensor, r_logits: torch.Tensor) -> tuple[float, float]:
    c, r = c_logits.float(), r_logits.float()
    gap = (c - r).abs().max().item()
    lr, lc = F.log_softmax(r, -1), F.log_softmax(c, -1)
    kl = (lr.exp() * (lr - lc)).sum().item()
    return gap, kl


def _summ(xs):
    t = torch.tensor(xs, dtype=torch.float64)
    return {"max": t.max().item(), "p99": t.quantile(0.99).item(), "mean": t.mean().item(), "n": len(xs)}


@torch.no_grad()
def teacher_forced(model, ids: torch.Tensor, prefill_len: int, interventions) -> dict:
    """Both paths see the same tokens. Reference = one no-cache forward; cached = prefill then 1 token/step."""
    T = ids.shape[1]
    with Hooks(model) as H:
        for p, l, fn in interventions:
            H.intervene(p, l, fn)
        ref = model(input_ids=ids, use_cache=False).logits[0]           # [T, V]
    gaps, kls, flips = [], [], 0
    with Hooks(model) as H:
        for p, l, fn in interventions:
            H.intervene(p, l, fn)
        cache = DynamicCache(config=model.config)
        out = model(input_ids=ids[:, :prefill_len], past_key_values=cache, use_cache=True)
        c = out.logits[0, -1]
        for t in range(prefill_len, T):
            g, k = _step_stats(c, ref[t - 1])
            gaps.append(g); kls.append(k)
            flips += int(c.argmax() != ref[t - 1].argmax())
            out = model(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True)
            c = out.logits[0, -1]
    return {"gap": _summ(gaps), "kl": _summ(kls), "argmax_flips": flips}


@torch.no_grad()
def free_run(model, prefix: torch.Tensor, steps: int, interventions) -> dict:
    """Greedy with cache, then no-cache recompute on the produced sequence."""
    T0 = prefix.shape[1]
    with Hooks(model) as H:
        for p, l, fn in interventions:
            H.intervene(p, l, fn)
        cache = DynamicCache(config=model.config)
        out = model(input_ids=prefix, past_key_values=cache, use_cache=True)
        toks, cl = [], []
        for _ in range(steps):
            c = out.logits[:, -1]
            cl.append(c[0].float())
            nxt = c.argmax(-1, keepdim=True)
            toks.append(nxt)
            out = model(input_ids=nxt, past_key_values=cache, use_cache=True)
        new = torch.cat(toks, 1)
        ref = model(input_ids=torch.cat([prefix, new], 1), use_cache=False).logits[0, T0 - 1:T0 - 1 + steps].float()
    cached = torch.stack(cl)
    top2 = ref.topk(2, -1).values
    margin = (top2[:, 0] - top2[:, 1])
    mism = (ref.argmax(-1) != new[0]).nonzero().flatten().tolist()
    return {"tokens": new[0].tolist(), "max_gap": (cached - ref).abs().max().item(),
            "mismatch_steps": mism, "mismatch_ref_margins": [margin[i].item() for i in mism],
            "first_logits": cached[0]}


def evaluate(results: dict, cfg: dict, strict_fp32: bool = False) -> dict:
    """Apply the pre-registered criteria. results[length][config] = {"tf": ..., "fr": ...}."""
    crit = cfg["criteria"]
    verdict = {}
    for L, per in results.items():
        g0 = max(per["none"]["tf"]["gap"]["max"], per.get("null_identity_hooks", per["none"])["tf"]["gap"]["max"])
        g0_eff = max(g0, crit["gap_floor"])
        tau = 2 * g0_eff
        verdict[L] = {"g0": g0, "tau": tau, "configs": {}}
        for name, r in per.items():
            ok, why = True, []
            if strict_fp32:
                lim = cfg["fp32_strict"]["max_logit_gap"]
                if r["tf"]["argmax_flips"] or r["fr"]["mismatch_steps"]:
                    ok = False; why.append("argmax mismatch in fp32")
                if max(r["tf"]["gap"]["max"], r["fr"]["max_gap"]) > lim:
                    ok = False; why.append(f"fp32 gap > {lim}")
            else:
                if r["tf"]["gap"]["max"] > 2 * g0_eff:
                    ok = False; why.append(f"tf gap {r['tf']['gap']['max']:.3f} > 2*g0 {2 * g0_eff:.3f}")
                bad = [m for m in r["fr"]["mismatch_ref_margins"] if m >= tau]
                if bad:
                    ok = False; why.append(f"{len(bad)} free-run flips with margin >= tau")
            verdict[L]["configs"][name] = {"pass": ok, "why": why,
                                           "tf_gap_max": r["tf"]["gap"]["max"], "tf_kl_max": r["tf"]["kl"]["max"],
                                           "tf_flips": r["tf"]["argmax_flips"],
                                           "fr_mismatch": len(r["fr"]["mismatch_steps"]),
                                           "fr_mismatch_margins": r["fr"]["mismatch_ref_margins"]}
    verdict["all_pass"] = all(c["pass"] for L in results for c in verdict[L]["configs"].values())
    return verdict
