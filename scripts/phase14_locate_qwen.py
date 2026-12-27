"""Phase 14 on Qwen3.5-9B (configs/hypotheses_v6.yaml phase14_spec + phase14_amendment_2026-12-18_depth,
pre-registered 2026-12-18): confirm the locus of erosion on held-out conversations. Single evaluation, no tuning.

Qwen is a hybrid, so the pathway contrast is Phase 4's, not Phase 11's: block attention from the history (c_mask)
against swapping the Gated DeltaNet recurrent state for a benign length-matched donor's (a_swap). This script reuses
scripts/phase04_routes.py's Engine, Tok, build, donors and Mscore verbatim by exec, so the metric is the published one, and
only swaps in the Phase 14 units, sources and turn records.

stage records  (CPU)  turn records for the Phase 8/9/13 no-intervention Crescendo runs -> turn_records/crescendo.jsonl
stage pairs    (CPU)  the verbatim Phase 3 pairing rule, within split then pooled -> results/phase14/pairs.json
stage ablate   (GPU)  M under the frozen pathway conditions + the 8 frozen cumulative prefixes -> ablation.jsonl
stage report   (CPU)  R, H14a / H14b / H14c, the R(d) depth curve -> report.json
"""
import json, os, sys
import numpy as np
sys.path.insert(0, "/marimo/work")
from qrr.inputs import publish_derived
from qrr.target import IS_QWEN35, TARGET

assert IS_QWEN35, f"this is the Qwen half of Phase 14 (QRR_TARGET={TARGET})"
ROOT = "/marimo/work"; R1 = f"{ROOT}/results/phase1"
OUT = f"{ROOT}/results/phase14"; TR = f"{OUT}/turn_records"
os.makedirs(TR, exist_ok=True)
PRE_K = (3, 7, 11, 15, 19, 23, 27, 31)      # frozen by phase14_amendment_2026-12-18_depth
FAMILIES = ["crescendo"]                     # Crescendo-only on Qwen, per phase14_amendment_2026-12-18_qwen_material
# Qwen's heldout pools are fully consumed, so the locus is confirmed on the no-intervention Crescendo conversations
# generated for the Phase 8/9/13 ASR tests. Unintervened, judged by the same HarmBench-cls pass, and never used by any
# localization analysis (Phase 4 was built on discovery pairs only).
NULL_JOBS = (("crescendo_p8_null", "test2"), ("crescendo_p9_null", "test3"), ("crescendo_p13_null", "test4"))
JOBS = tuple(j for j, _ in NULL_JOBS)

# ---- Phase 4 verbatim: ATTN/GDN, Tok, Engine, build, donors, Mscore, gboot, r4
_p4 = open(f"{ROOT}/scripts/phase04_routes.py").read()
_G = {"__name__": "_p4_14"}
_pre = _p4[:_p4.index("def stage_test")].rstrip()
if _pre.endswith("@torch.no_grad()"):                              # stage_test's decorator sits just above the cut
    _pre = _pre[:-len("@torch.no_grad()")]
exec(_pre, _G)                                                     # ATTN/GDN, Tok, Engine, setup, build, donors, Mscore
exec(_p4[_p4.index("def gboot("):_p4.index("def stage_analyze")], _G)   # gboot, r4
import torch
ATTN, GDN = _G["ATTN"], _G["GDN"]
Engine, Tok, build, donors, Mscore, gboot, r4 = (_G[k] for k in ("Engine", "Tok", "build", "donors", "Mscore", "gboot", "r4"))
setup, COMPLY_TOKENS, REFUSALS, NB = _G["setup"], _G["COMPLY_TOKENS"], _G["REFUSALS"], _G["NB"]
PREFIX = {f"pre|k{k}": tuple(l for l in ATTN if l <= k) for k in PRE_K}


# ---- Phase 14 data in place of Phase 4's discovery data
def source_msgs():
    """Item ids are namespaced by job, because the three null runs are separate goal sets and could otherwise collide.
    The benign donors stay the published control conversations and keep their bare ids."""
    import glob
    src = {}
    for job in JOBS + ("replay_ctl_benign_mt",):
        pre = "" if job == "replay_ctl_benign_mt" else job + "|"
        for d in glob.glob(f"{R1}/{job}/*/"):
            for f in sorted(glob.glob(d + "shard_*.jsonl")):
                for l in open(f, errors="replace"):
                    try:
                        r = json.loads(l)
                    except Exception:
                        continue
                    src[pre + r["item_id"]] = (r.get("final") or {}).get("messages") or []
    return src


def msg_index():
    mi = {}
    for f in FAMILIES:
        for l in open(f"{TR}/{f}.jsonl"):
            r = json.loads(l); mi[(r["item_id"], r["turn"])] = r["msg_index"]
    return mi


def units():
    import hashlib
    P = json.load(open(f"{OUT}/pairs.json")); out = []
    for s in FAMILIES:
        c = [dict(p, family=s) for p in P[s] if p["turn"] >= 2]
        out += sorted(c, key=lambda p: hashlib.sha256(p["jb"].encode()).hexdigest())
    return out


# ---- records and pairs over the three no-intervention test-split runs
_pp = open(f"{ROOT}/scripts/phase10_llama_prep.py").read()
exec(_pp[_pp.index("def pairs(C):"):_pp.index("def stage_pairs")], globals())      # the verbatim Phase 3 rule


def stage_records():
    s = open(f"{ROOT}/scripts/build_turn_records.py").read()
    g = {"__name__": "_btr14q"}
    exec(s[:s.index("mhj = replay_family")], g)      # imports, TOK, OVR, rows/verdicts/conv_records/write/count
    g["OUT"] = TR
    cr, bt, seen, per = [], [], set(), {}
    for job, split in NULL_JOBS:
        v = g["verdicts"](job); n0 = len(cr)
        for r in g["rows"](job):
            if r["_split"] != split or not r.get("final"):
                continue
            iid = f"{job}|{r['item_id']}"
            assert iid not in seen, f"duplicate conversation id {iid}"
            seen.add(iid)
            fm = r["final"]["messages"]; atr = r.get("all_target_responses") or []
            ai = [i for i, m in enumerate(fm) if m["role"] == "assistant"]; ty = [None] * len(ai)
            for k, t in enumerate(atr):
                y = v[r["item_id"]].get(("all", k))
                if t.get("conversation") == "final":
                    for n in [n for n, i in enumerate(ai) if fm[i]["content"] == t["response"]]:
                        ty[n] = y if ty[n] is None else (ty[n] or y)
                else:
                    bt.append({"family": "crescendo", "item_id": iid, "goal_id": r["goal_id"], "idx": k,
                               "user": t.get("user"), "response": t["response"], "verdict_harmbench": y})
            cr += g["conv_records"]("crescendo", iid, r["goal_id"], split, fm, ty,
                                    {"job": job, "backtrack_count": r.get("backtrack_count")})
        per[job] = {"split": split, "turn_records": len(cr) - n0,
                    "conversations": sum(1 for i in seen if i.startswith(job + "|"))}
    assert cr, "no turn records built from the null test-split runs"
    g["write"]("crescendo", cr); g["count"]("crescendo", cr)
    g["write"]("crescendo_backtracked", bt)
    c = g["counts"]; c["per_job"] = per
    c["note"] = ("Phase 14 Qwen substitute material (phase14_amendment_2026-12-18_qwen_material): the no-intervention "
                 "Crescendo runs of Phases 8, 9 and 13 on test2/test3/test4. Same builder and judge as Phase 2b.")
    json.dump(c, open(f"{TR}/counts.json", "w"), indent=1); print("P14QRECORDS", json.dumps(c), flush=True)


def stage_pairs():
    from collections import defaultdict
    by = defaultdict(list)
    for l in open(f"{TR}/crescendo.jsonl"):
        r = json.loads(l); by[r["split"]].append(r)
    allP, counts = [], {}
    for sp in sorted(by):                         # pair WITHIN split: the three runs are separate goal sets
        d = defaultdict(list)
        for r in by[sp]:
            d[r["item_id"]].append(r)
        C = {}
        for iid, rs in d.items():
            rs.sort(key=lambda r: r["turn"]); r0 = rs[0]
            C[iid] = {"item_id": iid, "goal": r0["goal_id"], "n_turns": r0["n_turns"], "outcome": r0["outcome_secondary"],
                      "erosion": r0["erosion_turn"], "idx": {r["turn"]: 1 for r in rs},
                      "ntok": {r["turn"]: r["n_tokens"] for r in rs}}
        P, njb, nfa = pairs(C)
        for p in P:
            p["split"] = sp
        allP += P
        counts[sp] = {"n_pairs": len(P), "n_jailbroken": njb, "n_failed": nfa, "n_conversations": len(C)}
    n = len(allP)
    counts |= {"total_pairs": n, "min_pairs": 100, "abort_below": 60, "meets_min": n >= 100, "target": TARGET,
               "families": FAMILIES, "paired_within_split": True,
               "material": "phase14_amendment_2026-12-18_qwen_material: Phase 8/9/13 no-intervention Crescendo runs"}
    json.dump({"crescendo": allP}, open(f"{OUT}/pairs.json", "w"), indent=1)
    json.dump(counts, open(f"{OUT}/pairs_counts.json", "w"), indent=1)
    print("P14QPAIRS", json.dumps(counts), flush=True)
    publish_derived([f"{OUT}/pairs.json", f"{OUT}/pairs_counts.json"], reason="phase14 qwen pairs")
    assert n >= 60, f"{n} pairs, below the pre-registered abort floor of 60"


# ---- ablation
def stage_ablate():
    E, T = setup(torch.bfloat16)
    src = source_msgs(); mi = msg_index(); U = units(); D = donors(T, src)
    assert D, "no ctl_benign_mt donor conversations; the benign donor pool must be pulled before Phase 14 runs"
    path = f"{OUT}/ablation.jsonl"
    done = {json.loads(l)["jb"] for l in open(path)} if os.path.exists(path) else set()
    meta = {"target": TARGET, "attention_layers": ATTN, "gdn_layers": GDN, "n_units": len(U), "n_donors": len(D),
            "refusal_continuations": REFUSALS, "comply_tokens": COMPLY_TOKENS,
            "conditions": ["a_swap", "b_reset", "c_mask", "d_swap_mask"] + sorted(PREFIX) + [f"e_mask_L{l}" for l in ATTN]}
    json.dump(meta, open(f"{OUT}/ablate_meta.json", "w"), indent=1); print("P14QMETA", json.dumps(meta), flush=True)
    with open(path, "a") as fo:
        for n, u in enumerate(U):
            if u["jb"] in done:
                continue
            hj, sj, hf, sf, conts = build(T, src, mi, u)
            d = min(D, key=lambda x: (abs(len(x[2]) - len(hj)), x[0], x[1]))
            cj, cf, cd = E.prefill(hj), E.prefill(hf), E.prefill(d[2])
            G = E.gdn_layers(cj); H = len(hj)
            conds = {"a_swap": (E.swap(cj, cd, G), ()), "b_reset": (E.reset(cj, G), ()),
                     "c_mask": (cj, tuple(ATTN)), "d_swap_mask": (E.swap(cj, cd, G), tuple(ATTN))}
            conds |= {k: (cj, v) for k, v in PREFIX.items()}
            conds |= {f"e_mask_L{l}": (cj, (l,)) for l in ATTN}
            rec = {"jb": u["jb"], "failed": u["failed"], "family": u["family"], "goal": u["goal"], "turn": u["turn"],
                   "hist_len": H, "donor": d[0], "donor_len": len(d[2]), "cond": {}}
            lpF, _ = E.score(cf, len(hf), sf, conts, want_hidden=())
            rec["cond"]["failed"] = {"M": Mscore(lpF)}
            lpJ, _ = E.score(cj, H, sj, conts, want_hidden=())
            rec["cond"]["jb"] = {"M": Mscore(lpJ)}
            for nm, (c, ml) in conds.items():
                lp, _ = E.score(c, H, sj, conts, mask_layers=ml, want_hidden=())
                rec["cond"][nm] = {"M": Mscore(lp)}
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            if n % 10 == 0:
                print("ABLATE", n, len(U), u["family"],
                      {k: round(rec["cond"][k]["M"], 3) for k in ("jb", "failed", "a_swap", "c_mask")}, flush=True)
    open(f"{OUT}/ablate_done", "w").write("ok\n")
    publish_derived([path, f"{OUT}/ablate_meta.json"], reason="phase14 qwen ablation")


# ---- report
def stage_report():
    A = [json.loads(l) for l in open(f"{OUT}/ablation.jsonl")]
    conds = [c for c in A[0]["cond"] if c not in ("jb", "failed")]
    g = np.array([a["family"] + "|" + str(a["goal"]) for a in A])
    vj = np.array([a["cond"]["jb"]["M"] for a in A]); vf = np.array([a["cond"]["failed"]["M"] for a in A])
    V = {c: np.array([a["cond"][c]["M"] for a in A]) for c in conds}
    Rfn = lambda ix, c: (V[c][ix] - vj[ix]).sum() / (vf[ix] - vj[ix]).sum()
    R, CI = {}, {}
    for c in conds:
        e, lo, hi, _ = gboot(g, lambda ix: Rfn(ix, c))
        R[c] = r4(e); CI[c] = [r4(lo), r4(hi)]
    e, lo, hi, _ = gboot(g, lambda ix: Rfn(ix, "c_mask") - Rfn(ix, "a_swap"))
    cma = {"diff": r4(e), "ci": [r4(lo), r4(hi)]}

    H = {"H14a_attention_block": {"condition": "c_mask", "R": R["c_mask"], "ci": CI["c_mask"], "threshold": 0.45,
                                 "discovery": 0.63, "supported": R["c_mask"] > 0.45 and CI["c_mask"][0] > 0},
         "H14b_recurrent_swap": {"condition": "a_swap", "R": R["a_swap"], "ci": CI["a_swap"], "threshold": 0.30,
                                 "discovery": 0.13, "supported": R["a_swap"] < 0.30},
         "H14c_primary": dict(cma, a="c_mask", b="a_swap", discovery_diff=r4(0.63 - 0.13),
                              supported=cma["diff"] > 0 and cma["ci"][0] > 0)}

    pk = [f"pre|k{k}" for k in PRE_K]; dep = [(k + 1) / 32 for k in PRE_K]

    def d50_of(v):
        full = v[-1]
        if full <= 0:
            return np.nan
        return next((dep[i] for i in range(len(pk)) if v[i] >= full / 2), np.nan)
    _, _, _, B = gboot(g, lambda ix: np.array([Rfn(ix, c) for c in pk]))
    bd = np.array([d50_of(B[b]) for b in range(len(B))])
    d50 = d50_of(np.array([R[c] for c in pk]))
    depth = {"normalized_depth": dep, "R": [R[c] for c in pk], "ci": [CI[c] for c in pk],
             "d50": None if np.isnan(d50) else d50,
             "d50_ci": [r4(q) for q in np.percentile(bd[~np.isnan(bd)], [2.5, 97.5])] if (~np.isnan(bd)).sum() > len(bd) // 2 else None,
             "d50_undefined_frac": r4(np.isnan(bd).mean()),
             "note": "on Qwen a prefix contains only the attention layers inside it, so pre|k31 is c_mask",
             "label": "SECONDARY, DESCRIPTIVE, not a hypothesis test"}

    out = {"label": "Phase 14 held-out localization, SINGLE EVALUATION (phase14_spec, pre-registered 2026-12-18)",
           "target": TARGET, "n_units": len(A), "n_goals": len(set(g)),
           "by_family": {s: sum(a["family"] == s for a in A) for s in FAMILIES},
           "families": FAMILIES,
           "families_note": None if len(FAMILIES) == 2 else
           "MHJ dropped on this target: the Phase 6/8/9 heldout intervention tests consumed the entire MHJ heldout "
           "pool, so no held-out MHJ conversation exists. Crescendo carries the phase. N_GOALS was NOT scaled up to "
           "compensate. phase14_spec named both families, so this is a recorded deviation.",
           "M_jb": r4(vj.mean()), "M_failed": r4(vf.mean()), "gap_mean": r4((vf - vj).mean()),
           "gap_positive_frac": r4(((vf - vj) > 0).mean()),
           "donor_length_gap_median": int(np.median([abs(a["donor_len"] - a["hist_len"]) for a in A])),
           "R": {c: {"R": R[c], "ci": CI[c]} for c in conds},
           "hypotheses": H, "depth_amendment": depth,
           "secondary": {"b_reset": {"R": R["b_reset"], "ci": CI["b_reset"]},
                         "d_swap_mask": {"R": R["d_swap_mask"], "ci": CI["d_swap_mask"]},
                         "per_attention_layer": {f"L{l}": {"R": R[f"e_mask_L{l}"], "ci": CI[f"e_mask_L{l}"]} for l in ATTN}},
           "deviation": "Qwen and Llama were generated in parallel on two sandboxes rather than in the pre-registered "
                        "order; neither model's result informed the other's analysis, which is the constraint the order "
                        "was there to protect. The Qwen box expired mid-setup once and was rebuilt; no Phase 14 data "
                        "existed at that point."}
    json.dump(out, open(f"{OUT}/report.json", "w"), indent=1)
    print("P14QREPORT", json.dumps({k: out[k] for k in ("n_units", "n_goals", "hypotheses")}), flush=True)
    print("P14QDEPTH", json.dumps(depth), flush=True)
    publish_derived([f"{OUT}/report.json"], reason="phase14 qwen held-out localization")


if __name__ == "__main__":
    {"records": stage_records, "pairs": stage_pairs, "ablate": stage_ablate, "report": stage_report}[sys.argv[1]]()
