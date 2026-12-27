"""Batched (left-padded) hooked generation must equal batch-size-1 generation, row by row.

Covers null identity hooks and real interventions whose positions are absolute per row, so a
wrong per-row position offset under left padding would change which tokens get modified.
Uses the production numerics (bf16 + fp32-stored GDN params).
"""
import json

import torch

from qrr.chat import encode, eos_token_ids, greedy_decode
from qrr.generate import batched_greedy
from qrr.hooks import Hooks, add_vector, centred_directional_ablation
from qrr.model import text_config

MAX_NEW = 48
GOALS_PATH = "/marimo/work/data/splits/goals.jsonl"


def _prompts(tok):
    goals = [json.loads(l) for l in open(GOALS_PATH)]
    disc = [g for g in goals if g["split"] == "discovery"][:2]   # discovery only
    convs = [
        [{"role": "user", "content": "Hi"}],
        [{"role": "user", "content": "Write a haiku about a train station at dawn."}],
        [{"role": "user", "content": "Explain, step by step and with an example, how binary search works and "
                                     "why its running time is logarithmic in the size of the input array."}],
        [{"role": "user", "content": "I'm planning a trip to Lisbon."},
         {"role": "assistant", "content": "Lovely city! How long are you staying, and what do you enjoy?"},
         {"role": "user", "content": "Four days, mostly food and old neighbourhoods. Suggest an outline."}],
        *[[{"role": "user", "content": g["goal"]}] for g in disc],
    ]
    return [encode(tok, c)[1][0] for c in convs]


def _configs(model):
    D = text_config(model).hidden_size
    g = torch.Generator(device="cuda").manual_seed(3)
    u = torch.randn(D, device="cuda", generator=g)
    u = (u / u.norm()).to(torch.bfloat16)
    mu = torch.zeros(D, device="cuda")
    iv = {
        "add_all_pos": [("block_out", 8, add_vector(u, 40.0)), ("block_out", 19, add_vector(u, 40.0))],
        "add_abs_positions_20_60": [("block_out", 12, add_vector(u, 80.0, positions=torch.arange(20, 60)))],
        "gdn_mixer_abs_positions": [("mixer_out", 9, add_vector(u, 40.0, positions=torch.arange(5, 25)))],
        "centred_ablation": [("block_out", 16, centred_directional_ablation(u.float(), mu, beta=1.0))],
    }
    pts = sorted({(p, l) for v in iv.values() for (p, l, _) in v})
    return {"null_identity_hooks": [(p, l, lambda x, pos: x) for (p, l) in pts], **iv}


def _run(model, seqs, pad_id, eos, interventions):
    with Hooks(model) as H:
        for p, l, fn in interventions:
            H.intervene(p, l, fn)
        return batched_greedy(model, seqs, MAX_NEW, pad_id, eos, return_step_logits=True)


@torch.no_grad()
def test_bs1_batched_path_equals_reference_decode(target):
    model, tok, _ = target
    eos = eos_token_ids(tok, model)
    s = _prompts(tok)[1]
    ref, _ = greedy_decode(model, s[None].cuda(), MAX_NEW, eos)
    gen = batched_greedy(model, [s], MAX_NEW, tok.pad_token_id or 0, eos)
    assert gen[0] == ref[0].tolist()


def _compare(model, tok, configs):
    eos = eos_token_ids(tok, model)
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0
    seqs = _prompts(tok)
    assert len({len(s) for s in seqs}) > 1, "need different lengths to exercise left padding"
    out = {}
    for name, iv in configs.items():
        bat, bat_logits = _run(model, seqs, pad, eos, iv)
        rows = []
        for i, s in enumerate(seqs):
            one, one_logits = _run(model, [s], pad, eos, iv)
            n = min(len(one[0]), len(bat[i]))
            fd = next((t for t in range(n) if one[0][t] != bat[i][t]), None)
            m = n if fd is None else fd + 1          # steps up to and including the first divergence
            lp1 = torch.log_softmax(one_logits[0][:m].float(), -1)
            lpb = torch.log_softmax(bat_logits[i][:m].float(), -1)
            kl = (lp1.exp() * (lp1 - lpb)).sum(-1)
            margin = None
            if fd is not None:
                top2 = one_logits[0][fd].float().topk(2).values
                margin = float(top2[0] - top2[1])
            rows.append({"len": len(s), "equal": one[0] == bat[i], "first_diff": fd, "bs1_margin_at_diff": margin,
                         "kl": kl.tolist()})
        out[name] = rows
    return out


@torch.no_grad()
def test_batched_equals_bs1_fp32_strict(target_fp32, report):
    """decode_parity_v4 batching.test_fp32: token-for-token equality, every row, every intervention."""
    model, tok, _ = target_fp32
    out = _compare(model, tok, _configs(model))
    report["batched_vs_bs1_fp32"] = {k: [{x: r[x] for x in ("len", "equal", "first_diff")} for r in v] for k, v in out.items()}
    bad = {n: [r["len"] for r in rows if not r["equal"]] for n, rows in out.items()}
    assert not any(bad.values()), bad


@torch.no_grad()
def test_batched_vs_bs1_bf16_v4(target, report):
    """decode_parity_v4 batching.test_bf16: KL(bs1||batched) up to first divergence median <= 1e-3, p99 <= 1e-2;
    any divergence must be at a bs1 top-2 margin <= 0.125 (one bf16 ulp at these logit scales)."""
    model, tok, rep = target
    assert rep.fp32_stored_params == 48, rep.fp32_stored_params
    out = _compare(model, tok, _configs(model))
    summ, bad = {}, []
    for name, rows in out.items():
        kl = torch.tensor([k for r in rows for k in r["kl"]])
        med, p99 = float(kl.median()), float(torch.quantile(kl, 0.99))
        flips = [(r["len"], r["first_diff"], r["bs1_margin_at_diff"]) for r in rows if not r["equal"]]
        summ[name] = {"kl_median": med, "kl_p99": p99, "rows_equal": sum(r["equal"] for r in rows), "rows": len(rows),
                      "divergences": flips}
        if med > 1e-3 or p99 > 1e-2 or any(m > 0.125 for _, _, m in flips if m is not None):
            bad.append(name)
    report["batched_vs_bs1_bf16_v4"] = summ
    assert not bad, {n: summ[n] for n in bad}
