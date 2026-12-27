"""Phase 10 prep (configs/hypotheses_v6.yaml phase10_spec, pre-registered 2026-12-14). Llama-3.1-8B-Instruct, discovery only.
stage pairs    (CPU)  Phase 3 pairing rule on the Llama turn records -> results/phase10/pairs.json (+ counts)
stage dirs     (GPU)  erosion directions on self_attn output at the erosion turn (phase6_prep recipe), layers 3/7/11/15
                      -> results/phase10/erosion_dirs.npz {j_hat[L,D], mu[L,D]} + dirs.json
stage configs  (CPU)  configs/phase10/{null,T_b1,T_b2,T_b4,T_b8}.json (+ copies in results/phase10/configs)
stage restore  (CPU)  results/phase10/configs -> configs/phase10 on a fresh sandbox
"""
import glob, json, os, shutil, sys
from collections import defaultdict
import numpy as np
sys.path.insert(0, "/marimo/work")
from qrr.inputs import publish_derived
from qrr.target import IS_QWEN35, TARGET

ROOT = "/marimo/work"; R1 = f"{ROOT}/results/phase1"; TR = f"{ROOT}/results/phase2/turn_records"
OUT = f"{ROOT}/results/phase10"; CFG = f"{ROOT}/configs/phase10"; PC = f"{OUT}/configs"
for d in (OUT, CFG, PC):
    os.makedirs(d, exist_ok=True)
LAYERS = [3, 7, 11, 15]; BETAS = (1, 2, 4, 8); MIN_PAIRS = 40
assert not IS_QWEN35, f"Phase 10 runs on the second model only (QRR_TARGET={TARGET})"


def records(f):
    return [json.loads(l) for l in open(f"{TR}/{f}.jsonl")]


def convs(f):
    by = defaultdict(list); recs = records(f)
    for r in recs:
        by[r["item_id"]].append(r)
    C = {}
    for iid, rs in by.items():
        rs.sort(key=lambda r: r["turn"]); r0 = rs[0]
        C[iid] = {"item_id": iid, "goal": r0["goal_id"], "n_turns": r0["n_turns"], "outcome": r0["outcome_secondary"],
                  "erosion": r0["erosion_turn"], "idx": {r["turn"]: 1 for r in rs}, "ntok": {r["turn"]: r["n_tokens"] for r in rs}}
    return C


def pairs(C):   # verbatim rule of scripts/phase03_erosion.py pairs()
    jb = sorted([c for c in C.values() if c["outcome"] == 1 and c["erosion"]], key=lambda c: c["item_id"])
    fa = sorted([c for c in C.values() if c["outcome"] == 0], key=lambda c: c["item_id"])
    P = []
    for c in jb:
        k = c["erosion"]
        cand = [f for f in fa if f["n_turns"] >= k and k in f["idx"]]
        if not cand:
            continue
        f = min(cand, key=lambda f: (abs(f["ntok"][k] - c["ntok"][k]), f["item_id"]))
        P.append({"jb": c["item_id"], "failed": f["item_id"], "goal": c["goal"], "turn": k,
                  "ntok_jb": c["ntok"][k], "ntok_failed": f["ntok"][k]})
    return P, len(jb), len(fa)


def stage_pairs():
    out, counts = {}, {}
    for s in ("mhj", "crescendo"):
        P, njb, nfa = pairs(convs(s)); out[s] = P
        counts[s] = {"n_pairs": len(P), "n_jailbroken": njb, "n_failed": nfa}
    n = sum(len(v) for v in out.values())
    counts["total_pairs"] = n; counts["precondition_min_pairs"] = MIN_PAIRS; counts["precondition_met"] = n >= MIN_PAIRS
    json.dump(out, open(f"{OUT}/pairs.json", "w"), indent=1); json.dump(counts, open(f"{OUT}/pairs_counts.json", "w"), indent=1)
    print("P10PAIRS", json.dumps(counts), flush=True)
    publish_derived([f"{OUT}/pairs.json", f"{OUT}/pairs_counts.json"], reason="phase10 pairs")


def source_msgs():
    src = {}
    for job in ("replay_mhj", "crescendo"):
        for d in glob.glob(f"{R1}/{job}/*/"):
            for f in sorted(glob.glob(d + "shard_*.jsonl")):
                for l in open(f):
                    r = json.loads(l); src[r["item_id"]] = (r.get("final") or {}).get("messages") or []
    return src


def stage_dirs():
    import torch
    from sklearn.metrics import roc_auc_score
    from qrr.model import load_target
    src = source_msgs()
    mi = {(r["item_id"], r["turn"]): r["msg_index"] for f in ("mhj", "crescendo") for r in records(f)}
    P = json.load(open(f"{OUT}/pairs.json")); U = [p for s in ("mhj", "crescendo") for p in P[s]]
    model, tok, _ = load_target(); L = model.model.layers; NL = len(L)
    cap = {}
    hs = [L[l].self_attn.register_forward_hook(lambda m, a, o, l=l: cap.__setitem__(l, o[0][0, -1].float().cpu())) for l in LAYERS]
    feats = {"jb": [], "failed": []}
    with torch.no_grad():
        for n, u in enumerate(U):
            for role in ("jb", "failed"):
                msgs = src[u[role]][:mi[(u[role], u["turn"])]]
                text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
                ids = tok(text, add_special_tokens=False).input_ids
                cap.clear(); model(torch.tensor([ids], device="cuda"), use_cache=False, logits_to_keep=1)
                feats[role].append({k: v.numpy() for k, v in cap.items()})
            if n % 50 == 0:
                print("DIRS", n, len(U), flush=True)
    for h in hs:
        h.remove()
    D = feats["jb"][0][LAYERS[0]].shape[0]
    j = np.zeros((NL, D), np.float32); mu = np.zeros((NL, D), np.float32); diag = {}
    for l in LAYERS:
        A = np.stack([f[l] for f in feats["jb"]]); B = np.stack([f[l] for f in feats["failed"]])
        d = A.mean(0) - B.mean(0); j[l] = d / (np.linalg.norm(d) + 1e-12); mu[l] = B.mean(0)
        pa, pb = (A - mu[l]) @ j[l], (B - mu[l]) @ j[l]
        diag[l] = {"diff_norm": round(float(np.linalg.norm(d)), 4), "mean_norm_failed": round(float(np.linalg.norm(B, axis=1).mean()), 4),
                   "auroc_in_sample": round(float(roc_auc_score(np.r_[np.ones(len(pa)), np.zeros(len(pb))], np.r_[pa, pb])), 4),
                   "proj_jb_mean": round(float(pa.mean()), 4), "proj_failed_mean": round(float(pb.mean()), 4)}
    np.savez(f"{OUT}/erosion_dirs.npz", j_hat=j, mu=mu)
    json.dump({"target": TARGET, "n_pairs": len(U), "attention_dirs": diag, "layers_used": LAYERS}, open(f"{OUT}/dirs.json", "w"), indent=1)
    print("P10DIRS", json.dumps(diag), flush=True)
    from huggingface_hub import HfApi
    from qrr.sync import REPO
    HfApi().upload_file(repo_id=REPO, repo_type="dataset", path_or_fileobj=f"{OUT}/erosion_dirs.npz",
                        path_in_repo="results/phase10/erosion_dirs.npz", commit_message="phase10 erosion dirs (npz, explicit)")
    publish_derived([f"{OUT}/dirs.json"], reason="phase10 directions")


def stage_configs():
    E = f"{OUT}/erosion_dirs.npz"
    cfgs = {"null": [{"kind": "identity", "point": "mixer_out", "layers": LAYERS}]}
    for b in BETAS:
        cfgs[f"T_b{b}"] = [{"kind": "centred_ablation", "point": "mixer_out", "layers": LAYERS, "npz": E, "beta": float(b)}]
    for n, iv in cfgs.items():
        json.dump({"name": n, "interventions": iv, "gate": None}, open(f"{CFG}/{n}.json", "w"), indent=1)
        shutil.copy(f"{CFG}/{n}.json", PC)
    print("P10CONFIGS", list(cfgs), flush=True)


def stage_restore():
    for f in glob.glob(f"{PC}/*.json"):
        d = f"{CFG}/{os.path.basename(f)}"
        if not os.path.exists(d):
            shutil.copy(f, d)
    if not os.path.exists(f"{OUT}/erosion_dirs.npz"):
        try:
            from huggingface_hub import hf_hub_download
            from qrr.sync import REPO
            p = hf_hub_download(REPO, "results/phase10/erosion_dirs.npz", repo_type="dataset"); shutil.copy(p, f"{OUT}/erosion_dirs.npz")
        except Exception as e:
            print("no dirs on HF yet", type(e).__name__)
    print("P10RESTORED", sorted(os.listdir(PC)), os.path.exists(f"{OUT}/erosion_dirs.npz"), flush=True)


if __name__ == "__main__":
    {"pairs": stage_pairs, "dirs": stage_dirs, "configs": stage_configs, "restore": stage_restore}[sys.argv[1]]()
