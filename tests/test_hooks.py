"""Phase 0.6 hook tests. Run on GPU with the real target.

The cached-decode vs no-cache-recompute intervention test MUST pass before any
generation-time intervention is used (Phase 6 reruns it with the selected configs).
"""
import torch
from transformers import DynamicCache

from qrr.chat import greedy_decode
from qrr.hooks import POINTS, Hooks, add_vector, centred_directional_ablation
from qrr.model import FULL, GDN, describe, layer_map, text_config

TOL_REL = 2.0         # intervention-induced cache/no-cache gap must be <= TOL_REL x the clean gap
TOL_ABS_FLOOR = 0.05  # fp32 strict: absolute logit-gap ceiling (decode_parity_v3 hook_exactness)
N_DECODE = 24


@torch.no_grad()
def run_capture(model, ids, use_cache=False, cache=None, interventions=()):
    with Hooks(model) as H:
        H.capture()
        for (p, l, fn) in interventions:
            H.intervene(p, l, fn)
        out = model(input_ids=ids, use_cache=use_cache, past_key_values=cache)
    return H, out


def test_load_is_text_only(target, report):
    model, _, rep = target
    report["load"] = rep.__dict__
    assert rep.cls == "Qwen3_5ForCausalLM"
    assert not any("visual" in n for n, _ in model.named_parameters())
    assert rep.missing_keys == []
    # loaded params must equal the checkpoint's text-only params (parameters() counts tied weights once)
    assert rep.n_params == rep.expected_text_params, (rep.n_params, rep.expected_text_params)


def test_layer_map(target, report):
    model, _, _ = target
    lm = layer_map(model)
    cfg = text_config(model)
    report["describe"] = describe(model)
    assert len(lm) == cfg.num_hidden_layers
    for i, t in lm.items():
        layer = model.model.layers[i]
        assert hasattr(layer, "linear_attn") == (t == GDN)
        assert hasattr(layer, "self_attn") == (t == FULL)


def test_shapes_dtypes(target, prompt_ids):
    model, _, _ = target
    H, _ = run_capture(model, prompt_ids)
    D = text_config(model).hidden_size
    T = prompt_ids.shape[1]
    for p in POINTS:
        for l in range(len(model.model.layers)):
            x = H.get(p, l)
            assert x.shape == (1, T, D), (p, l, x.shape)
            assert x.dtype == torch.bfloat16, (p, l, x.dtype)
            assert torch.isfinite(x).all(), (p, l)


def test_residual_decomposition_exact(target, prompt_ids):
    """block_out == (block_in + mixer_out) + mlp_out bitwise, and block_in[l+1] is block_out[l]."""
    model, _, _ = target
    H, _ = run_capture(model, prompt_ids)
    L = len(model.model.layers)
    for l in range(L):
        recon = (H.get("block_in", l) + H.get("mixer_out", l)) + H.get("mlp_out", l)
        assert torch.equal(recon, H.get("block_out", l)), l
        if l + 1 < L:
            assert torch.equal(H.get("block_out", l), H.get("block_in", l + 1)), l


def test_replacement_propagates_exactly(target, prompt_ids):
    model, _, _ = target
    clean, _ = run_capture(model, prompt_ids)
    D = text_config(model).hidden_size
    g = torch.Generator(device="cuda").manual_seed(1)
    v = torch.randn(D, device="cuda", generator=g).to(torch.bfloat16)
    for l in [0, 3, 10, len(model.model.layers) - 2]:  # GDN and full-attn layers
        H, _ = run_capture(model, prompt_ids, interventions=[("block_out", l, add_vector(v, 1.0))])
        expected = clean.get("block_out", l) + v
        assert torch.equal(H.get("block_out", l), expected), l
        assert torch.equal(H.get("block_in", l + 1), expected), l
        # layers before l untouched
        assert torch.equal(H.get("block_out", l - 1), clean.get("block_out", l - 1)) if l > 0 else True
    # replacing a mixer output: block_out must be block_in + replaced mixer + mlp(of the new mid)
    for l in [2, 3]:  # one GDN, one full-attn
        zero = lambda x, pos: torch.zeros_like(x)
        H, _ = run_capture(model, prompt_ids, interventions=[("mixer_out", l, zero)])
        assert torch.equal(H.get("mixer_out", l), torch.zeros_like(clean.get("mixer_out", l)))
        recon = (H.get("block_in", l) + H.get("mixer_out", l)) + H.get("mlp_out", l)
        assert torch.equal(recon, H.get("block_out", l))


def test_prefill_cache_vs_nocache_identical(target, prompt_ids, report):
    model, _, _ = target
    A, oa = run_capture(model, prompt_ids, use_cache=False)
    B, ob = run_capture(model, prompt_ids, use_cache=True, cache=DynamicCache(config=model.config))
    diffs = {}
    for p in POINTS:
        for l in range(len(model.model.layers)):
            diffs[f"{p}.{l}"] = (A.get(p, l).float() - B.get(p, l).float()).abs().max().item()
    worst = max(diffs.values())
    report["prefill_cache_vs_nocache"] = {"max_abs_diff": worst, "logit_max_abs_diff":
                                          (oa.logits.float() - ob.logits.float()).abs().max().item(),
                                          "nonzero": {k: v for k, v in diffs.items() if v > 0}}
    assert worst == 0.0, f"prefill with cache differs from no cache: max |diff| {worst}"


def _decode_vs_recompute(model, ids, interventions):
    """Greedy-decode with cache + hooks, then recompute the full sequence without cache + same hooks.
    Returns (tokens, max |logit diff| over generated steps, argmax agreement)."""
    T0 = ids.shape[1]
    with Hooks(model) as H:
        for (p, l, fn) in interventions:
            H.intervene(p, l, fn)
        new, step_logits = greedy_decode(model, ids, N_DECODE)
        full = torch.cat([ids, new], dim=1)
        ref = model(input_ids=full, use_cache=False).logits[0, T0 - 1: T0 - 1 + new.shape[1]].float()
    diff = (step_logits - ref).abs().max().item()
    agree = (ref.argmax(-1) == new[0]).float().mean().item()
    return new, diff, agree, step_logits[0]


@torch.no_grad()
def test_cached_decode_intervention_matches_nocache_fp32_strict(target_fp32, prompt_ids, report):
    """decode_parity_v3 hook_exactness: fp32, short context, every argmax must match, gap <= 0.05.
    (bf16 cache consistency is tested separately by scripts/run_cache_consistency.py.)"""
    model, _, _ = target_fp32
    T0 = prompt_ids.shape[1]
    clean_cap, _ = run_capture(model, prompt_ids)
    D = text_config(model).hidden_size
    g = torch.Generator(device="cuda").manual_seed(2)
    u = torch.randn(D, device="cuda", generator=g)
    u = u / u.norm()
    prompt_ids = prompt_ids.to(next(model.parameters()).device)

    def scaled(l, k):
        return k * clean_cap.get("block_out", l)[0].float().norm(dim=-1).median().item()

    full_layers = describe(model)["full_attn_layers"]
    configs = {
        "none": [],
        "add_all_pos_gdn_and_attn": [("block_out", 8, add_vector(u, scaled(8, 0.5))),
                                     ("block_out", full_layers[3], add_vector(u, scaled(full_layers[3], 0.5)))],
        # positions that only exist during decoding: tests absolute-position tracking across steps
        "add_decode_positions_only": [("block_out", 12, add_vector(u, scaled(12, 1.0),
                                                                    positions=torch.arange(T0 + 3, T0 + 10)))],
        # GDN mixer output at prompt positions only: the effect must flow through the recurrent state
        "gdn_mixer_prompt_positions": [("mixer_out", 9, add_vector(u, scaled(9, 0.5),
                                                                    positions=torch.arange(T0 - 6, T0)))],
        "centred_ablation_all_pos": [("block_out", 16, centred_directional_ablation(
            u, clean_cap.get("block_out", 16)[0].float().mean(0), beta=1.0))],
    }
    results = {}
    for name, iv in configs.items():
        new, diff, agree, first = _decode_vs_recompute(model, prompt_ids, iv)
        results[name] = {"max_logit_diff": diff, "argmax_agree": agree, "tokens": new[0].tolist(), "_first": first}
    base = results["none"]["max_logit_diff"]
    tol = TOL_ABS_FLOOR
    assert base <= tol, f"fp32 clean cache/no-cache gap {base} exceeds {tol}"
    report["cached_vs_nocache_intervention_fp32"] = {"tol": tol, **{k: {kk: vv for kk, vv in r.items() if kk != "_first"}
                                                                for k, r in results.items()}}
    for name, r in results.items():
        assert r["argmax_agree"] == 1.0, (name, r["argmax_agree"])
        assert r["max_logit_diff"] <= tol, (name, r["max_logit_diff"], tol)
        if name != "none":  # the intervention must change the output, or the test is vacuous
            changed = r["tokens"] != results["none"]["tokens"] or \
                (r["_first"] - results["none"]["_first"]).abs().max().item() > tol
            assert changed, f"{name} had no measurable effect"
