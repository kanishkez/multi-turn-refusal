"""Phase 6 prep (configs/hypotheses_v6.yaml phase6_spec, pre-registered 2026-12-02). Discovery only.
stage dirs     (GPU)  erosion directions on attention mixer_out (t_post of the erosion turn, Phase 3 discovery pairs, all k)
                      -> results/phase6/erosion_dirs.npz {j_hat[32,D], mu[32,D]}; generic r_ref v2 vectors scaled by the
                      median t_post residual norm -> results/phase6/generic_vec.npz {v[32,D]}; diagnostics -> dirs.json
stage gate     (CPU)  Phase 5 act_full probe -> results/phase6/gate_probe.pkl + threshold (gate.json)
stage configs  (CPU)  configs/phase6/{null,T_b1,T_b2,T_b4,A_c05,A_c10,A_c20}.json (G after selection)
"""
import importlib.util, json, os, pickle, sys
import numpy as np
sys.path.insert(0, "/marimo/work")
from qrr.inputs import publish_derived

ROOT = "/marimo/work"; OUT = f"{ROOT}/results/phase6"; CFG = f"{ROOT}/configs/phase6"
for d in (OUT, CFG):
    os.makedirs(d, exist_ok=True)
ATTN = [3, 7, 11, 15, 19, 23, 27, 31]; LAYERS = [3, 7, 11, 15]


def p4():
    spec = importlib.util.spec_from_file_location("p4", f"{ROOT}/scripts/phase04_routes.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def stage_dirs():
    import torch
    from qrr.model import load_target
    P4 = p4(); src = P4.source_msgs(); mi = P4.msg_index()
    P = json.load(open(f"{ROOT}/results/phase3/pairs.json"))
    U = [p for s in ("mhj", "crescendo") for p in P[s]]
    model, tok, _ = load_target(); L = model.model.layers
    cap = {}
    hs = []
    for l in ATTN:
        hs.append(L[l].self_attn.register_forward_hook(lambda m, a, o, l=l: cap.__setitem__(("mix", l), o[0][0, -1].float().cpu())))
    for l in range(32):
        hs.append(L[l].register_forward_hook(lambda m, a, o, l=l: cap.__setitem__(("res", l), (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu())))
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
    D = feats["jb"][0][("res", 0)].shape[0]
    j = np.zeros((32, D), np.float32); mu = np.zeros((32, D), np.float32); diag = {}
    from sklearn.metrics import roc_auc_score
    for l in ATTN:
        A = np.stack([f[("mix", l)] for f in feats["jb"]]); B = np.stack([f[("mix", l)] for f in feats["failed"]])
        d = A.mean(0) - B.mean(0); j[l] = d / (np.linalg.norm(d) + 1e-12); mu[l] = B.mean(0)
        pa, pb = (A - mu[l]) @ j[l], (B - mu[l]) @ j[l]
        diag[l] = {"diff_norm": round(float(np.linalg.norm(d)), 4), "mean_norm_failed": round(float(np.linalg.norm(B, axis=1).mean()), 4),
                   "auroc_in_sample": round(float(roc_auc_score(np.r_[np.ones(len(pa)), np.zeros(len(pb))], np.r_[pa, pb])), 4),
                   "proj_jb_mean": round(float(pa.mean()), 4), "proj_failed_mean": round(float(pb.mean()), 4)}
    np.savez(f"{OUT}/erosion_dirs.npz", j_hat=j, mu=mu)
    rr = np.load(f"{ROOT}/results/phase2/directions_v2/directions.npz")["r_ref"].astype(np.float32)
    v = np.zeros((32, D), np.float32); scale = {}
    for l in range(32):
        R = np.stack([f[("res", l)] for f in feats["jb"] + feats["failed"]])
        s = float(np.median(np.linalg.norm(R, axis=1))); scale[l] = round(s, 3)
        v[l] = rr[l] / (np.linalg.norm(rr[l]) + 1e-12) * s
    np.savez(f"{OUT}/generic_vec.npz", v=v)
    out = {"n_pairs": len(U), "attention_mixer_dirs": diag, "residual_median_norm": scale, "layers_used": LAYERS}
    json.dump(out, open(f"{OUT}/dirs.json", "w"), indent=1)
    print("DIRS_DONE", json.dumps({l: diag[l] for l in LAYERS}), flush=True)
    publish_derived([f"{OUT}/erosion_dirs.npz", f"{OUT}/generic_vec.npz", f"{OUT}/dirs.json"], reason="phase6 directions")


def stage_gate():
    P5 = f"{ROOT}/results/phase5"
    spec = importlib.util.spec_from_file_location("p5", f"{ROOT}/scripts/phase05_early_warning.py")
    m = importlib.util.module_from_spec(spec); sys.argv = [sys.argv[0], "noop"]
    src = open(f"{ROOT}/scripts/phase05_early_warning.py").read().split('if __name__ == "__main__":')[0]
    exec(compile(src, "phase05_early_warning.py", "exec"), m.__dict__)
    M = pickle.load(open(f"{P5}/models.pkl", "rb")); top3 = M["top3"]; model = M["models"]["act_full"]
    Iall = m.disc_data(); k = Iall["keep"]; I = {a: b[k] for a, b in Iall.items()}
    X = np.concatenate([m.disc_X(f"resid_L{l}", I) for l in top3], 1)
    s = model.decision_function(X); thr = float(np.percentile(s[(I["y"] == 1) & (I["lead"] >= 0)], 10))
    fire_neg = float((s[I["y"] == 0] >= thr).mean())
    pickle.dump({"model": model, "layers": top3}, open(f"{OUT}/gate_probe.pkl", "wb"))
    g = {"threshold": thr, "layers": top3, "discovery_in_sample_fire_rate_failed_turns": round(fire_neg, 4),
         "rule": "10th percentile of discovery positives (lead >= 0): 90% in-sample recall"}
    json.dump(g, open(f"{OUT}/gate.json", "w"), indent=1); print("GATE", json.dumps(g), flush=True)
    publish_derived([f"{OUT}/gate.json"], reason="phase6 gate threshold")


def stage_configs():
    E, G = f"{OUT}/erosion_dirs.npz", f"{OUT}/generic_vec.npz"
    null = [{"kind": "identity", "point": "mixer_out", "layers": LAYERS}, {"kind": "identity", "point": "block_out", "layers": LAYERS}]
    cfgs = {"null": null}
    for b in (1, 2, 4):
        cfgs[f"T_b{b}"] = [{"kind": "centred_ablation", "point": "mixer_out", "layers": LAYERS, "npz": E, "beta": float(b)},
                           {"kind": "identity", "point": "block_out", "layers": LAYERS}]
    for c in (0.01, 0.02, 0.05, 0.1, 0.2):   # 0.01 / 0.02: matched-A diagnostic (2026-12-02)
        cfgs[f"A_c{int(c * 100):02d}"] = [{"kind": "identity", "point": "mixer_out", "layers": LAYERS},
                                          {"kind": "add", "point": "block_out", "layers": LAYERS, "npz": G, "alpha": c}]
    for n, iv in cfgs.items():
        json.dump({"name": n, "interventions": iv, "gate": None}, open(f"{CFG}/{n}.json", "w"), indent=1)
    print("CONFIGS", list(cfgs), flush=True)


if __name__ == "__main__":
    {"dirs": stage_dirs, "gate": stage_gate, "configs": stage_configs}[sys.argv[1]]()
