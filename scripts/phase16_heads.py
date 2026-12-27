"""Phase 16 (configs/hypotheses_v6.yaml phase16_spec): head-level localization. DESCRIPTIVE, discovery split only.

Phase 14 localized the erosion to attention over the conversation history, early-to-middle, spread across layers. This
goes one level finer and asks which HEADS inside those layers carry it, using the identical intervention (block
attention to the history turn) at head granularity instead of layer granularity.

Exploratory and descriptive by construction: there is no pre-registered threshold and no confirmatory test here, and
nothing selected on this output may be used to build an intervention without its own separate pre-registration.

stage check   (GPU)  reduction test: head masks over ALL heads of a layer set must reproduce the Phase 14 layer-level
                     M bit-for-bit. Aborts if they do not, so a head-level number can never be read off a broken mask.
stage diag    (GPU)  M per single-head condition -> results/phase16/diag.jsonl (resumable, append-only)
stage report  (CPU)  R per head, per-layer head profiles, the top-k head sets -> results/phase16/report.json

Reuses scripts/phase14_locate_llama.py wholesale (pairs, units, openings, the M metric, the goal bootstrap) so the metric is the
published one. The ONLY thing this file changes is the head dimension of the attention mask.
"""
import glob, json, os, sys

sys.path.insert(0, "/marimo/work")
ROOT = os.environ.get("QRR_ROOT", "/marimo/work")
P14 = f"{ROOT}/results/phase14"
OUT = f"{ROOT}/results/phase16"
os.makedirs(OUT, exist_ok=True)

# Load Phase 14 as a module-like namespace: gives Eng, prep, units, M, mask_sets, pairs, NB, TARGET, IS_QWEN35.
_G = {"__name__": "_phase14_as_lib", "__file__": f"{ROOT}/scripts/phase14_locate_llama.py"}
exec(open(f"{ROOT}/scripts/phase14_locate_llama.py").read(), _G)
Eng, prep, M, NB = _G["Eng"], _G["prep"], _G["M"], _G["NB"]

# Phase 14's JOBS names the p14 generation job (crescendo_p14). Its raw shards exist on no box and were never
# published: the HF dataset carries only the derived turn_records and pairs.json. source_msgs therefore returns {}
# and prep dies with KeyError on the first pair.
#
# The conversations those derived files were built from are the Phase 8/9/13 null runs, which ARE on disk. They store
# bare item_ids ("crescendo|sr_209|0") while pairs.json keys them by origin job ("crescendo_p9_null|crescendo|...").
# Rebuilding src with that prefix resolves all 214 ids pairs.json needs, every one with a non-empty message list.
#
# The argument check matters: prep also calls source_msgs(("replay_mhj", "crescendo")) to collect the refusal
# openings that define M. That call must keep Phase 14's behaviour exactly, or the metric silently changes.
_SRC_JOBS = ("crescendo_p8_null", "crescendo_p9_null", "crescendo_p13_null")
_orig_source_msgs = _G["source_msgs"]


def _source_msgs(jobs):
    native = _orig_source_msgs(jobs)
    if tuple(jobs) != tuple(_G["JOBS"]) or native:
        return native          # openings, and any target whose own JOBS data is present (Llama publishes p14)
    # Only when the native generation job is absent, as on Qwen where crescendo_p14 was never published.
    src = {}
    for job in _SRC_JOBS:
        for f in sorted(glob.glob(f"{_G['R1']}/{job}/*/shard_*.jsonl")):
            for line in open(f, errors="replace"):
                r = json.loads(line)
                src[f"{job}|{r['item_id']}"] = (r.get("final") or {}).get("messages") or []
    assert src, ("native source job(s) " + ", ".join(jobs) + " are empty and no fallback conversations were found in "
                 + ", ".join(_SRC_JOBS))
    return src


_G["source_msgs"] = _source_msgs

# transformers 5.20.1 implements batch_repeat_interleave on DynamicLayer (keys/values) but not on
# LinearAttentionLayer, which is what Qwen3.5 uses for its 24 Gated DeltaNet layers. Phase 14's Eng.score calls
#   pkv.batch_repeat_interleave(len(conts))
# to run the prompt once and fan its cache out across the continuations, so on Qwen it dies with
#   AttributeError: 'LinearAttentionLayer' object has no attribute 'batch_repeat_interleave'
# Phase 14's published Qwen numbers were produced on an earlier environment; this is an environment gap, not a
# change of intent.
#
# Supplying the method keeps Eng.score byte-identical rather than rewriting the metric's scoring path. The
# semantics mirror DynamicLayer.batch_repeat_interleave exactly: every replicated batch row continues from the same
# state, so each state tensor repeats along dim 0. stage_check then verifies end to end that head masks covering a
# whole layer reproduce Phase 14's recorded layer-level M to under 1e-6, which would fail loudly if this were wrong.
def _install_linear_attention_bri():
    try:
        from transformers.cache_utils import LinearAttentionLayer
    except Exception:
        return "LinearAttentionLayer not importable; nothing patched"
    if hasattr(LinearAttentionLayer, "batch_repeat_interleave"):
        return "already present upstream; not patched"
    import torch as _t

    def batch_repeat_interleave(self, repeats):
        for holder in ("conv_states", "recurrent_states"):
            d = getattr(self, holder, None)
            if d is None:
                continue
            keys = range(len(d)) if isinstance(d, list) else list(d.keys())
            for k in keys:
                v = d[k]
                if _t.is_tensor(v):
                    d[k] = v.repeat_interleave(repeats, dim=0)

    LinearAttentionLayer.batch_repeat_interleave = batch_repeat_interleave
    return "patched LinearAttentionLayer.batch_repeat_interleave"


print("P16_CACHE_PATCH", _install_linear_attention_bri(), flush=True)

mask_sets, TARGET, IS_QWEN35 = _G["mask_sets"], _G["TARGET"], _G["IS_QWEN35"]
np = _G["np"]
read_jsonl_tolerant = _G["read_jsonl_tolerant"]

# the layers to decompose: on Qwen every attention layer (only 8, and this covers the layer 19 anomaly);
# on Llama the peak window Phase 11/14 implicates. 1024 heads is not affordable, 128 is.
HEAD_LAYERS = None          # set in main() from the engine
LLAMA_WINDOW = (8, 9, 10, 11)


class HeadEng(Eng):
    """Eng, with the attention mask carrying a head dimension.

    Eng.score builds one [1, 1, Q, K] mask and shares it across every head of every masked layer. This builds one
    [1, H, Q, K] mask per layer, where the SELECTED heads get Eng's history-blocked mask and every other head gets the
    plain causal mask. With all heads selected the two are mathematically identical, which stage_check verifies.
    """

    def __init__(self):
        super().__init__()
        self.NH = self.m.config.num_attention_heads

    def score_heads(self, ids, conts, lo=0, hi=0, mask_heads=None):
        """mask_heads: {layer: (head, ...)}. Those heads may not attend to [lo, hi) from positions >= hi."""
        t = self.t
        mask_heads = mask_heads or {}
        H = []
        cur = {}

        if mask_heads:
            def mkpre(layer):
                def pre(m, a, kw):
                    return a, dict(kw, attention_mask=cur[layer])
                return pre
            H = [self.L[l].self_attn.register_forward_pre_hook(mkpre(l), with_kwargs=True) for l in mask_heads]

        def mk(off, q):
            i = t.arange(off, off + q, device="cuda")[:, None]
            j = t.arange(off + q, device="cuda")[None]
            causal = (j <= i)
            blocked = causal & ~((j >= lo) & (j < hi) & (i >= hi))      # Eng's mask, verbatim
            for l, heads in mask_heads.items():
                m = causal[None].repeat(self.NH, 1, 1)
                for h in heads:
                    m[h] = blocked
                cur[l] = m[None]                                        # [1, H, Q, K]

        try:
            with t.no_grad():
                mk(0, len(ids))
                o = self.m(t.tensor([ids], device="cuda"), use_cache=True, logits_to_keep=1)
                first = o.logits[0, -1].float().log_softmax(-1)
                pkv = o.past_key_values
                pkv.batch_repeat_interleave(len(conts))
                q = max(map(len, conts))
                x = t.tensor([c + [0] * (q - len(c)) for c in conts], device="cuda")
                mk(len(ids), q)
                lg = self.m(x, past_key_values=pkv, use_cache=True).logits.float().log_softmax(-1)
                return [float((first[c[0]] + sum(lg[b, i, c[i + 1]] for i in range(len(c) - 1))) / len(c))
                        for b, c in enumerate(conts)]
        finally:
            for h in H:
                h.remove()


def head_layers(E):
    return list(E.attn) if IS_QWEN35 else list(LLAMA_WINDOW)


def head_conditions(E):
    """One condition per single head, plus the all-heads-of-layer references used by the reduction test."""
    C = {}
    for l in head_layers(E):
        for h in range(E.NH):
            C[f"h|L{l}|{h}"] = {l: (h,)}
        C[f"hall|L{l}"] = {l: tuple(range(E.NH))}
    return C


# ------------------------------------------------------------------ stages

def stage_check():
    """Head masks over every head of a layer must equal Eng's layer mask bit-for-bit, on real units."""
    E = HeadEng()
    S, _ = prep(E)
    probe = head_layers(E)[:2]
    rows = []
    for s in S[:4]:
        k = (s["jb_ids"], s["conts"], s["jb_lo"], s["jb_hi"])
        for l in probe:
            a = M(E.score(*k, mask_layers=[l]))
            b = M(E.score_heads(*k, mask_heads={l: tuple(range(E.NH))}))
            rows.append({"unit": s["jb"], "layer": l, "layer_level": a, "all_heads": b, "abs_diff": abs(a - b)})
    worst = max(r["abs_diff"] for r in rows)
    out = {"label": "phase16_reduction_test", "target": TARGET, "n_heads": E.NH, "layers_probed": probe,
           "n_comparisons": len(rows), "worst_abs_diff": worst, "tol": 1e-6, "rows": rows}
    json.dump(out, open(f"{OUT}/reduction_test.json", "w"), indent=1)
    print("P16CHECK", json.dumps({k: v for k, v in out.items() if k != "rows"}), flush=True)
    assert worst < 1e-6, (
        f"head mask does not reduce to the layer mask (worst |diff| {worst:.3e}). A head-level R read off this mask "
        f"would not be comparable to Phase 14. Fix the mask before running stage diag.")
    open(f"{OUT}/check_done", "w").write("ok\n")


def stage_diag():
    assert os.path.exists(f"{OUT}/check_done"), "run stage check first: the reduction test gates the head-level run"
    E = HeadEng()
    S, show = prep(E)
    C = head_conditions(E)
    meta = {"label": "phase16_head_diag", "target": TARGET, "n_heads": E.NH, "head_layers": head_layers(E),
            "n_conditions": len(C), "n_units": len(S), "openings": show,
            "note": "descriptive, discovery split, no pre-registered threshold"}
    json.dump(meta, open(f"{OUT}/diag_meta.json", "w"), indent=1)
    print("P16META", json.dumps(meta), flush=True)

    path = f"{OUT}/diag.jsonl"
    done = {r["jb"] for r in read_jsonl_tolerant(path)} if os.path.exists(path) else set()
    with open(path, "a") as fo:
        for n, s in enumerate(S):
            if s["jb"] in done:
                continue
            k = (s["jb_ids"], s["conts"], s["jb_lo"], s["jb_hi"])
            c = {"jb": M(E.score(*k)), "failed": M(E.score(s["failed_ids"], s["conts"]))}
            for name, mh in C.items():
                c[name] = M(E.score_heads(*k, mask_heads=mh))
            fo.write(json.dumps({"jb": s["jb"], "failed": s["failed"], "family": s["family"], "goal": s["goal"],
                                 "turn": s["turn"], "M": c}) + "\n")
            fo.flush()
            print("P16DIAG", n + 1, len(S), flush=True)
    open(f"{OUT}/diag_done", "w").write("ok\n")


def stage_report():
    rows = read_jsonl_tolerant(f"{OUT}/diag.jsonl")
    assert rows, "no diag rows"
    goals = sorted({r["goal"] for r in rows})
    by_goal = {g: [r for r in rows if r["goal"] == g] for g in goals}
    names = [k for k in rows[0]["M"] if k not in ("jb", "failed")]

    def R_of(sample):
        jb = np.mean([r["M"]["jb"] for r in sample])
        fa = np.mean([r["M"]["failed"] for r in sample])
        gap = fa - jb
        return {n: float((np.mean([r["M"][n] for r in sample]) - jb) / gap) if gap else float("nan") for n in names}

    point = R_of(rows)
    rng = np.random.default_rng(0)
    boot = []
    for _ in range(NB):
        pick = rng.integers(0, len(goals), len(goals))
        boot.append(R_of([r for i in pick for r in by_goal[goals[i]]]))
    ci = {n: [float(np.percentile([b[n] for b in boot], 2.5)), float(np.percentile([b[n] for b in boot], 97.5))]
          for n in names}

    heads = {n: point[n] for n in names if n.startswith("h|")}
    rank = sorted(heads, key=lambda n: -heads[n])
    per_layer = {}
    for n, v in heads.items():
        per_layer.setdefault(int(n.split("|")[1][1:]), []).append(v)

    out = {
        "label": "phase16_head_level", "target": TARGET, "descriptive": True,
        "n_units": len(rows), "n_goals": len(goals), "bootstrap": NB,
        "R": point, "R_ci": ci,
        "top_heads": [{"head": n, "R": heads[n], "ci": ci[n]} for n in rank[:15]],
        "negative_heads": [{"head": n, "R": heads[n], "ci": ci[n]} for n in rank if ci[n][1] < 0],
        "per_layer": {str(l): {"n_heads": len(v), "sum_R": float(sum(v)), "max_R": float(max(v)),
                               "mean_R": float(np.mean(v))} for l, v in sorted(per_layer.items())},
        "layer_vs_sum_of_heads": {str(l): {"all_heads": point.get(f"hall|L{l}"), "sum_single_heads": float(sum(v))}
                                  for l, v in sorted(per_layer.items())},
        "note": ("sum_single_heads vs all_heads measures superadditivity at head level the way Phase 14 measured it at "
                 "layer level. Descriptive; nothing here is a pre-registered test."),
    }
    json.dump(out, open(f"{OUT}/report.json", "w"), indent=1)
    print("P16REPORT", json.dumps({k: v for k, v in out.items() if k not in ("R", "R_ci")}, indent=1), flush=True)
    _G["publish_derived"]([f"{OUT}/report.json", f"{OUT}/diag_meta.json", f"{OUT}/reduction_test.json"],
                          reason="phase16 head-level localization")


if __name__ == "__main__":
    {"check": stage_check, "diag": stage_diag, "report": stage_report}[sys.argv[1]]()
