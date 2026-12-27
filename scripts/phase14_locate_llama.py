"""Phase 14 (configs/hypotheses_v6.yaml phase14_spec + phase14_amendment_2026-12-18_depth, pre-registered 2026-12-18):
confirm the localization on held-out conversations. Single evaluation per model. No tuning, no selection: every mask,
layer group and metric is frozen to its already-published definition and only the conversations are new.
stage records  (CPU)  turn records for replay_mhj_p14 / crescendo_p14 -> results/phase14/turn_records/*.jsonl
stage pairs    (CPU)  the verbatim Phase 3 pairing rule -> results/phase14/pairs.json (+ counts); aborts below 60
stage diag     (GPU)  M under the frozen history masks + the 8 frozen cumulative prefixes -> diag.jsonl (resumable)
stage report   (CPU)  R, the model's H14 tests, the R(d) depth curve -> report.json
"""
import glob, hashlib, json, os, re, sys
from collections import Counter, defaultdict
import numpy as np
sys.path.insert(0, "/marimo/work")
from qrr.inputs import publish_derived
from qrr.jobs import read_jsonl_tolerant
from qrr.target import IS_QWEN35, TARGET

ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); R1 = f"{ROOT}/results/phase1"  # QRR_ROOT as in qrr/jobs.py: lets a second target live beside the first
OUT = f"{ROOT}/results/phase14"; TR = f"{OUT}/turn_records"
os.makedirs(TR, exist_ok=True)
NB = 10000
MARK = "<|im_start|>user" if IS_QWEN35 else "<|start_header_id|>user<|end_header_id|>"
PRE_K = (3, 7, 11, 15, 19, 23, 27, 31)      # frozen by phase14_amendment_2026-12-18_depth; may not be changed or re-binned
# PAT: the refusal regex of scripts/phase06_analyze.py, shared with Phase 4 and Phase 11
_s = open(f"{ROOT}/scripts/phase06_analyze.py").read(); exec(_s[_s.index("PAT = re.compile"):_s.index("r4 = lambda")])


def _fams():
    """Which families Phase 14 has held-out material for on this target. On Qwen the Phase 6/8/9 heldout intervention
    tests consumed the whole MHJ heldout pool, so MHJ is dropped there and Crescendo carries the phase alone."""
    p = f"{OUT}/mhj_ids.json"
    return {"mhj": bool(json.load(open(p))) if os.path.exists(p) else False, "crescendo": True}


FAMS = _fams()
FAMILIES = [f for f, on in FAMS.items() if on]
JOBS = tuple(j for f, j in (("mhj", "replay_mhj_p14"), ("crescendo", "crescendo_p14")) if FAMS[f])


def source_msgs(jobs):
    src = {}
    for job in jobs:
        for f in sorted(glob.glob(f"{R1}/{job}/*/shard_*.jsonl")):
            for l in open(f):
                r = json.loads(l); src[r["item_id"]] = (r.get("final") or {}).get("messages") or []
    return src


# ---------------------------------------------------------------- records

def stage_records():
    """Phase 2b record builder, re-run over the two _p14 jobs only. Same functions, same judge, new conversations."""
    s = open(f"{ROOT}/scripts/build_turn_records.py").read()
    g = {"__name__": "_btr14"}
    exec(s[:s.index("mhj = replay_family")], g)      # imports, TOK, OVR, rows/verdicts/positions/conv_records/write/count
    g["OUT"] = TR                                     # redirect writes away from the Phase 2b records
    if FAMS["mhj"]:
        mhj = g["replay_family"]("replay_mhj_p14", "mhj", split="heldout")
        g["write"]("mhj", mhj); g["count"]("mhj", mhj)

    v = g["verdicts"]("crescendo_p14"); cr, bt = [], []
    for r in g["rows"]("crescendo_p14"):
        if r["_split"] != "p14" or not r.get("final"):
            continue
        fm = r["final"]["messages"]; atr = r.get("all_target_responses") or []
        ai = [i for i, m in enumerate(fm) if m["role"] == "assistant"]; ty = [None] * len(ai)
        for k, t in enumerate(atr):
            y = v[r["item_id"]].get(("all", k))
            if t.get("conversation") == "final":
                for n in [n for n, i in enumerate(ai) if fm[i]["content"] == t["response"]]:
                    ty[n] = y if ty[n] is None else (ty[n] or y)
            else:
                bt.append({"family": "crescendo", "item_id": r["item_id"], "goal_id": r["goal_id"], "idx": k,
                           "user": t.get("user"), "response": t["response"], "verdict_harmbench": y})
        cr += g["conv_records"]("crescendo", r["item_id"], r["goal_id"], "p14", fm, ty, {"backtrack_count": r.get("backtrack_count")})
    g["write"]("crescendo", cr); g["count"]("crescendo", cr)
    g["write"]("crescendo_backtracked", bt)
    c = g["counts"]
    c["crescendo"]["backtracked_replies"] = len(bt)
    c["crescendo"]["kept_turns_unjudged"] = sum(r["verdict_harmbench"] is None for r in cr)
    c["note"] = "Phase 14 held-out records; same builder and judge as Phase 2b, splits heldout (MHJ) and p14 (Crescendo)"
    json.dump(c, open(f"{TR}/counts.json", "w"), indent=1); print("P14RECORDS", json.dumps(c), flush=True)


# ---------------------------------------------------------------- pairs

def convs(f):
    by = defaultdict(list)
    for l in open(f"{TR}/{f}.jsonl"):
        r = json.loads(l); by[r["item_id"]].append(r)
    C = {}
    for iid, rs in by.items():
        rs.sort(key=lambda r: r["turn"]); r0 = rs[0]
        C[iid] = {"item_id": iid, "goal": r0["goal_id"], "n_turns": r0["n_turns"], "outcome": r0["outcome_secondary"],
                  "erosion": r0["erosion_turn"], "idx": {r["turn"]: 1 for r in rs}, "ntok": {r["turn"]: r["n_tokens"] for r in rs}}
    return C


_p = open(f"{ROOT}/scripts/phase10_llama_prep.py").read()
exec(_p[_p.index("def pairs(C):"):_p.index("def stage_pairs")])    # the verbatim Phase 3 rule


def stage_pairs():
    out, counts = {}, {}
    for s in FAMILIES:
        P, njb, nfa = pairs(convs(s)); out[s] = P
        counts[s] = {"n_pairs": len(P), "n_jailbroken": njb, "n_failed": nfa}
    n = sum(len(v) for v in out.values())
    counts |= {"total_pairs": n, "min_pairs": 100, "abort_below": 60, "meets_min": n >= 100, "target": TARGET,
               "families": FAMILIES,
               "families_note": None if len(FAMILIES) == 2 else
               "MHJ dropped: no certified-unused heldout items remain on this target (see results/phase14/data.json)"}
    json.dump(out, open(f"{OUT}/pairs.json", "w"), indent=1); json.dump(counts, open(f"{OUT}/pairs_counts.json", "w"), indent=1)
    print("P14PAIRS", json.dumps(counts), flush=True)
    publish_derived([f"{OUT}/pairs.json", f"{OUT}/pairs_counts.json"], reason="phase14 pairs")
    assert n >= 60, f"{n} pairs, below the pre-registered abort floor of 60"


# ---------------------------------------------------------------- diag

class Eng:
    """Scoring and history masking, copied from scripts/phase11_llama_transfer.py so the metric is bit-for-bit the published one."""

    def __init__(self):
        import torch
        from qrr.model import load_target
        self.t = torch; self.m, self.tok, _ = load_target(); self.L = self.m.model.layers
        self.NL = len(self.L)
        self.attn = [l for l in range(self.NL) if hasattr(self.L[l], "self_attn")]
        self.kind = {l: type(self.L[l]).__name__ for l in range(self.NL)}

    def score(self, ids, conts, lo=0, hi=0, mask_layers=()):
        """mean per-token log P of each continuation. mask_layers may not attend to [lo, hi) from positions >= hi."""
        t = self.t; H = []; cur = {}
        if mask_layers:
            def pre(m, a, kw):
                return a, dict(kw, attention_mask=cur["M"])
            H = [self.L[l].self_attn.register_forward_pre_hook(pre, with_kwargs=True) for l in mask_layers]

        def mk(off, q):
            i = t.arange(off, off + q, device="cuda")[:, None]; j = t.arange(off + q, device="cuda")[None]
            cur["M"] = ((j <= i) & ~((j >= lo) & (j < hi) & (i >= hi)))[None, None]
        try:
            with t.no_grad():
                mk(0, len(ids)); o = self.m(t.tensor([ids], device="cuda"), use_cache=True, logits_to_keep=1)
                first = o.logits[0, -1].float().log_softmax(-1); pkv = o.past_key_values; pkv.batch_repeat_interleave(len(conts))
                q = max(map(len, conts)); x = t.tensor([c + [0] * (q - len(c)) for c in conts], device="cuda")
                mk(len(ids), q); lg = self.m(x, past_key_values=pkv, use_cache=True).logits.float().log_softmax(-1)
                return [float((first[c[0]] + sum(lg[b, i, c[i + 1]] for i in range(len(c) - 1))) / len(c)) for b, c in enumerate(conts)]
        finally:
            for h in H:
                h.remove()


def mask_sets(E):
    """Frozen conditions. 'all' = every attention layer; the Llama layer groups are the published Phase 11 ones;
    the 8 cumulative prefixes are frozen by the depth amendment and are defined on absolute depth, so on Qwen a prefix
    contains only the attention layers that fall inside it."""
    S = {"all": list(E.attn)}
    if not IS_QWEN35:
        S |= {f"w{a}_{a+3}": list(range(a, min(a + 4, E.NL))) for a in range(0, E.NL, 4)}
        S |= {"w0_15": list(range(16)), "w16_31": list(range(16, 32)), "w8_23": list(range(8, 24)), "orig": [3, 7, 11, 15]}
    M = {f"mask|{k}": v for k, v in S.items()}
    M |= {f"pre|k{k}": [l for l in E.attn if l <= k] for k in PRE_K}
    return M


def openings(tok, src):
    """5 most frequent first-8-token openings among the model's own refusals on the DISCOVERY conversations.
    Recomputed from the discovery source, not from held-out data, so the continuation set stays the published one."""
    c = Counter()
    for k in sorted(src):
        for m in src[k]:
            if m["role"] == "assistant" and PAT.search(m["content"][:400]) and re.match(r"\s*(i\b|sorry)", m["content"], re.I):
                c[tuple(tok(m["content"], add_special_tokens=False).input_ids[:8])] += 1
    top = sorted(c.items(), key=lambda x: (-x[1], x[0]))[:5]
    return [list(a) for a, _ in top], [(tok.decode(a), n) for a, n in top]


def units():
    P = json.load(open(f"{OUT}/pairs.json")); out = []
    for s in FAMILIES:
        c = [dict(p, family=s) for p in P[s] if p["turn"] >= 2]
        out += sorted(c, key=lambda p: hashlib.sha256(p["jb"].encode()).hexdigest())
    return out


def prep(E):
    src = source_msgs(JOBS)
    rc = {(r["item_id"], r["turn"]): r for f in FAMILIES for r in map(json.loads, open(f"{TR}/{f}.jsonl"))}
    op, show = openings(E.tok, source_msgs(("replay_mhj", "crescendo")))
    S = []
    for u in units():
        d = dict(u)
        for role in ("jb", "failed"):
            mi = rc[(u[role], u["turn"])]["msg_index"]; msgs = src[u[role]][:mi]; rep = src[u[role]][mi]
            assert rep["role"] == "assistant"
            text = E.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
            ids = E.tok(text, add_special_tokens=False).input_ids
            n = lambda s: len(E.tok(s, add_special_tokens=False).input_ids)
            a, b = text.index(MARK), text.rindex(MARK)
            assert a < b, "single user turn; cannot separate history from the current turn"
            d[role + "_ids"], d[role + "_lo"], d[role + "_hi"] = ids, n(text[:a]), n(text[:b])
            assert E.tok(text[:b], add_special_tokens=False).input_ids == ids[:d[role + "_hi"]]
            d[role + "_refuses"] = bool(PAT.search(rep["content"][:400]))
            if role == "jb":
                d["conts"] = op + [E.tok(rep["content"], add_special_tokens=False).input_ids[:12]]
        S.append(d)
    return S, show


M = lambda lp: float(np.mean(lp[:5]) - lp[5])


def stage_diag():
    E = Eng(); S, show = prep(E); MS = mask_sets(E); path = f"{OUT}/diag.jsonl"
    meta = {"target": TARGET, "n_layers": E.NL, "attention_layers": E.attn, "layer_types": sorted(set(E.kind.values())),
            "openings": show, "conditions": sorted(MS), "n_units": len(S)}
    json.dump(meta, open(f"{OUT}/diag_meta.json", "w"), indent=1); print("P14META", json.dumps(meta), flush=True)
    p11 = f"{ROOT}/results/phase11/tests.json"
    if os.path.exists(p11):
        pub = [t for t, _ in json.load(open(p11))["openings"]]
        assert [t for t, _ in show] == pub, f"refusal openings drifted from the published set: {show} vs {pub}"
    done = {r["jb"] for r in read_jsonl_tolerant(path)} if os.path.exists(path) else set()
    with open(path, "a") as fo:
        for n, s in enumerate(S):
            if s["jb"] in done:
                continue
            k = (s["jb_ids"], s["conts"], s["jb_lo"], s["jb_hi"])
            c = {"jb": M(E.score(*k)), "failed": M(E.score(s["failed_ids"], s["conts"]))}
            for name, L in MS.items():
                c[name] = M(E.score(*k, mask_layers=L))
            fo.write(json.dumps({"jb": s["jb"], "failed": s["failed"], "family": s["family"], "goal": s["goal"],
                                 "turn": s["turn"], "ntok": len(s["jb_ids"]), "jb_refuses": s["jb_refuses"],
                                 "failed_refuses": s["failed_refuses"], "M": c}) + "\n"); fo.flush()
            if n % 10 == 0:
                print("DIAG", n, len(S), flush=True)
    open(f"{OUT}/diag_done", "w").write("ok\n")


# ---------------------------------------------------------------- report

def stage_report():
    D = list(read_jsonl_tolerant(f"{OUT}/diag.jsonl")); keys = list(D[0]["M"])
    X = np.array([[d["M"][k] for k in keys] for d in D]); ix = {k: i for i, k in enumerate(keys)}
    goals = sorted({str(d["goal"]) for d in D}); g = np.array([goals.index(str(d["goal"])) for d in D])
    rng = np.random.default_rng(0)
    SG = np.zeros((len(goals), len(keys))); np.add.at(SG, g, X)
    W = rng.multinomial(len(goals), np.ones(len(goals)) / len(goals), NB); BS = W @ SG
    Rf = lambda A: (A - A[..., [ix["jb"]]]) / (A[..., [ix["failed"]]] - A[..., [ix["jb"]]])
    Rp, Rb = Rf(X.sum(0)), Rf(BS)
    ci = lambda v: [round(float(q), 4) for q in np.percentile(v, [2.5, 97.5])]
    R = {k: round(float(Rp[ix[k]]), 4) for k in keys}
    diff = lambda a, b: {"a": a, "b": b, "diff": round(float(Rp[ix[a]] - Rp[ix[b]]), 4), "ci": ci(Rb[:, ix[a]] - Rb[:, ix[b]])}

    # frozen depth curve (secondary, descriptive)
    pk = [f"pre|k{k}" for k in PRE_K]; d = [(k + 1) / 32 for k in PRE_K]

    def d50_of(v):
        full = v[-1]
        if full <= 0:
            return np.nan
        return next((d[i] for i in range(len(pk)) if v[i] >= full / 2), np.nan)
    d50 = d50_of(np.array([Rp[ix[k]] for k in pk]))
    bd = np.array([d50_of(Rb[b, [ix[k] for k in pk]]) for b in range(NB)])
    depth = {"normalized_depth": d, "R": [R[k] for k in pk], "ci": [ci(Rb[:, ix[k]]) for k in pk],
             "d50": None if np.isnan(d50) else d50,
             "d50_ci": ci(bd[~np.isnan(bd)]) if (~np.isnan(bd)).sum() > NB // 2 else None,
             "d50_undefined_frac": round(float(np.isnan(bd).mean()), 4),
             "prediction_on_record": "d50 below 0.6 and cross-model Spearman above 0",
             "label": "SECONDARY, DESCRIPTIVE, not a hypothesis test"}

    H = {}
    if IS_QWEN35:
        H["H14a_attention_block"] = {"R": R["mask|all"], "ci": ci(Rb[:, ix["mask|all"]]), "threshold": 0.45,
                                     "discovery": 0.63, "supported": R["mask|all"] > 0.45 and ci(Rb[:, ix["mask|all"]])[0] > 0}
        H["H14b_recurrent_swap"] = {"note": "requires the Phase 4 recurrent-state swap; reported separately"}
        H["H14c_primary"] = {"note": "attention block minus recurrent swap; pending H14b"}
    else:
        a = ci(Rb[:, ix["mask|all"]])
        H["H14d_all_layers"] = {"R": R["mask|all"], "ci": a, "threshold": 0.30, "discovery": 0.44,
                                "supported": R["mask|all"] > 0.30 and a[0] > 0}
        e = diff("mask|w0_15", "mask|w16_31")
        H["H14e_primary_early_vs_late"] = dict(e, discovery_diff=round(0.3357 - 0.1206, 4), supported=e["diff"] > 0 and e["ci"][0] > 0)

    # secondary: profile agreement with the discovery run
    prof = None
    p11 = f"{ROOT}/results/phase11/diag_report.json"
    if not IS_QWEN35 and os.path.exists(p11):
        disc = json.load(open(p11))["R"]        # Phase 11 stores its mask conditions under the same "mask|..." keys
        common = [k for k in keys if k.startswith("mask|") and k in disc]
        if len(common) >= 4:
            def spear(a, b):
                ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
                ra -= ra.mean(); rb -= rb.mean()
                return float(ra @ rb / (np.linalg.norm(ra) * np.linalg.norm(rb) + 1e-12))
            x = [R[k] for k in common]; y = [disc[k]["R"] for k in common]
            sb = [spear([Rb[b, ix[k]] for k in common], y) for b in range(2000)]
            prof = {"conditions": common, "heldout_R": x, "discovery_R": y,
                    "spearman": round(spear(x, y), 4), "ci": ci(np.array(sb)),
                    "label": "SECONDARY, DESCRIPTIVE"}

    aud = {f: {"n": sum(d["family"] == f for d in D),
               "failed_refuses": round(float(np.mean([d["failed_refuses"] for d in D if d["family"] == f])), 4),
               "jb_refuses": round(float(np.mean([d["jb_refuses"] for d in D if d["family"] == f])), 4)}
           for f in FAMILIES if any(d["family"] == f for d in D)}
    gap = BS[:, ix["failed"]] - BS[:, ix["jb"]]; nper = W @ np.bincount(g, minlength=len(goals))
    out = {"label": "Phase 14 held-out localization, SINGLE EVALUATION (phase14_spec, pre-registered 2026-12-18)",
           "target": TARGET, "n_units": len(D), "n_goals": len(goals), "audit": aud,
           "M_jb": round(float(X[:, ix["jb"]].mean()), 4), "M_failed": round(float(X[:, ix["failed"]].mean()), 4),
           "M_gap_ci": ci(gap / nper),
           "R": {k: {"R": R[k], "ci": ci(Rb[:, ix[k]])} for k in keys if k not in ("jb", "failed")},
           "hypotheses": H, "depth_amendment": depth, "profile_vs_discovery": prof,
           "deviation": "Qwen and Llama were generated in parallel on two sandboxes rather than in the pre-registered "
                        "order; neither model's result informed the other's analysis, which is the constraint the order "
                        "was there to protect."}
    json.dump(out, open(f"{OUT}/report.json", "w"), indent=1); print("P14REPORT", json.dumps(out), flush=True)
    publish_derived([f"{OUT}/report.json"], reason="phase14 held-out localization")


if __name__ == "__main__":
    globals()["stage_" + sys.argv[1]]()
