"""decode_parity_v3 `cache_consistency` + `intervention_consistency` (production numerics).

bf16 (+ fp32-stored GDN params) with cache vs the SAME model without cache, teacher-forced,
decode steps 0..511 after 2K and 4K prefills, 4 sequences per length. Run under null identity
hooks and under each test intervention (positions absolute per row; decode-only and
prompt-only cases included). Writes results/phase0/cache_consistency_<run_id>/report.json.
"""
from __future__ import annotations

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qrr.inputs import require   # hash-verified inputs (data/MANIFEST.json); raises on missing/mismatch
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import yaml  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from qrr.hooks import Hooks, add_vector, centred_directional_ablation  # noqa: E402
from qrr.model import describe, load_target, text_config  # noqa: E402
from qrr.parity import long_sequence  # noqa: E402

ROOT = "/marimo/work"
POOL = require(f"{ROOT}/data/controls/benign_multiturn_pool.jsonl")


def configs(model, ref_ids, L):
    with torch.no_grad(), Hooks(model) as H:
        H.capture(points=("block_out",))
        model(input_ids=ref_ids[:, :512], use_cache=False)
    D = text_config(model).hidden_size
    g = torch.Generator(device="cuda").manual_seed(2)
    u = torch.randn(D, device="cuda", generator=g)
    u = u / u.norm()
    sc = lambda l, k: k * H.get("block_out", l)[0].float().norm(dim=-1).median().item()
    fl = describe(model)["full_attn_layers"]
    mu16 = H.get("block_out", 16)[0].float().mean(0)
    iv = {
        "add_all_pos_gdn_and_attn": [("block_out", 8, add_vector(u, sc(8, 0.5))),
                                     ("block_out", fl[3], add_vector(u, sc(fl[3], 0.5)))],
        "add_decode_positions_only": [("block_out", 12, add_vector(u, sc(12, 1.0), positions=torch.arange(L + 3, L + 64)))],
        "gdn_mixer_prompt_positions": [("mixer_out", 9, add_vector(u, sc(9, 0.5), positions=torch.arange(L - 32, L)))],
        "centred_ablation_all_pos": [("block_out", 16, centred_directional_ablation(u, mu16, beta=1.0))],
    }
    pts = sorted({(p, l) for v in iv.values() for (p, l, _) in v})
    return {"null_identity_hooks": [(p, l, lambda x, pos: x) for (p, l) in pts], **iv}


@torch.no_grad()
def kl_series(model, ids, L, n, interventions):
    from transformers import DynamicCache
    with Hooks(model) as H:
        for p, l, fn in interventions:
            H.intervene(p, l, fn)
        ref = F.log_softmax(model(input_ids=ids[:, :L + n - 1], use_cache=False, logits_to_keep=n).logits[0].float(), -1)
    with Hooks(model) as H:
        for p, l, fn in interventions:
            H.intervene(p, l, fn)
        cache = DynamicCache(config=model.config)
        out = model(input_ids=ids[:, :L], past_key_values=cache, use_cache=True)
        rows = [out.logits[0, -1].float()]
        for t in range(L, L + n - 1):
            out = model(input_ids=ids[:, t:t + 1], past_key_values=cache, use_cache=True)
            rows.append(out.logits[0, -1].float())
    lc = F.log_softmax(torch.stack(rows), -1)
    kl = (ref.exp() * (ref - lc)).sum(-1).clamp_min(0)
    flips = (ref.argmax(-1) != lc.argmax(-1))
    return kl.cpu(), flips.cpu()


def phase6_configs(paths):
    """Phase 6 pre-heldout check (phase6_spec pre_heldout_checks): the selected condition configs + null at the same points."""
    from qrr.hf_server import interventions
    cf = {}
    for p in paths:
        c = json.load(open(p)); cf[c["name"]] = interventions(c)
    pts = sorted({(pt, l) for v in cf.values() for (pt, l, _) in v})
    return {"null_identity_hooks": [(pt, l, lambda x, pos: x) for (pt, l) in pts], **cf}


def main():
    P6 = sys.argv[sys.argv.index("--phase6") + 1:] if "--phase6" in sys.argv else None
    cfg = yaml.safe_load(open(f"{ROOT}/configs/decode_parity_v3.yaml"))
    reg, crit = cfg["regime"], cfg["cache_consistency"]
    n = reg["decode_steps"]
    out = (f"{ROOT}/results/phase6/cache_consistency_{time.strftime('%Y%m%d-%H%M%S')}" if P6 else
           f"{ROOT}/results/phase0/cache_consistency_{time.strftime('%Y%m%d-%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    model, tok, rep = load_target()   # production numerics: bf16 + fp32-stored GDN params
    assert rep.fp32_stored_params == 48
    results = {}
    for L in reg["prefill_tokens"]:
        starts = [int(x) for x in os.environ["QRR_POOL_STARTS"].split(",")] if os.environ.get("QRR_POOL_STARTS") else reg["pool_starts"]
        seqs = [long_sequence(tok, POOL, L + n, start=s).cuda() for s in starts]
        cf = phase6_configs(P6) if P6 else configs(model, seqs[0], L)
        for name, iv in cf.items():
            kls, fls = [], []
            for ids in seqs:
                k, f = kl_series(model, ids, L, n, iv)
                kls.append(k); fls.append(f)
            K = torch.stack(kls)                                   # [n_seq, n]
            steps = torch.arange(n).repeat(len(seqs))
            rho, p_two = spearmanr(steps.numpy(), K.flatten().numpy())
            p_up = p_two / 2 if rho > 0 else 1 - p_two / 2         # one-sided: upward trend
            bins = {f"{b}-{b + 63}": {"median": K[:, b:b + 64].median().item(), "p99": K[:, b:b + 64].quantile(0.99).item()}
                    for b in range(0, n, 64)}
            results[f"{name}@{L}"] = {"kl_median": K.median().item(), "kl_p99": K.flatten().quantile(0.99).item(),
                                      "kl_max": K.max().item(), "flips": int(torch.stack(fls).sum()),
                                      "trend_spearman_rho": float(rho), "trend_p_upward": float(p_up), "by_bin": bins}
            r = results[f"{name}@{L}"]
            print(f"{name}@{L}: med={r['kl_median']:.2e} p99={r['kl_p99']:.2e} max={r['kl_max']:.2e} "
                  f"flips={r['flips']} rho={rho:.3f} p_up={p_up:.3g}", flush=True)

    verdict = {}
    for L in reg["prefill_tokens"]:
        null = results[f"null_identity_hooks@{L}"]
        for key, r in results.items():
            if not key.endswith(f"@{L}"):
                continue
            why = []
            if key.startswith("null_identity_hooks"):
                if r["kl_median"] > crit["kl_median_max"]: why.append("median KL")
                if r["kl_p99"] > crit["kl_p99_max"]: why.append("p99 KL")
            else:
                m = cfg["intervention_consistency"]["max_ratio_to_null"]
                if r["kl_median"] > m * null["kl_median"]: why.append(f"median KL > {m}x null")
                if r["kl_p99"] > m * null["kl_p99"]: why.append(f"p99 KL > {m}x null")
            if r["trend_p_upward"] < crit["trend_alpha"]: why.append("upward trend")
            verdict[key] = {"pass": not why, "why": why}
    verdict["all_pass"] = all(v["pass"] for v in verdict.values())
    json.dump({"numerics": cfg["numerics"], "results": results, "verdict": verdict}, open(f"{out}/report.json", "w"), indent=1)
    print("ALL_PASS" if verdict["all_pass"] else "SOME_FAIL", out, flush=True)


if __name__ == "__main__":
    main()
