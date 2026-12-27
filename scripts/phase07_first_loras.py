"""Phase 7 (configs/hypotheses_v6.yaml phase7_spec, pre-registered 2026-12-02): LoRA adapters that STRENGTHEN refusal.
stage train 7a   targeted LoRA (attention layers 3/7/11/15 q/k/v/o): representation + refusal + retain-KL losses
stage train 7b   XGuard-Train SFT (all linear layers) mixed 50/50 with UltraChat, leakage exclusions
-> results/phase7/adapters/<name>/ (adapter only, never merged) + results/phase7/train_<name>.json (published)
Evaluation: configs/phase6/P7a.json / P7b.json through qrr/hf_server.py (adapter key), same protocol as Phase 6.
"""
import glob, importlib.util, json, math, os, random, sys, time
import numpy as np
import torch
sys.path.insert(0, "/marimo/work")
from qrr.inputs import publish_derived, require
from qrr.jobs import read_jsonl_tolerant

ROOT = "/marimo/work"; OUT = f"{ROOT}/results/phase7"; R1 = f"{ROOT}/results/phase1"
os.makedirs(OUT, exist_ok=True)
LAYERS = [3, 7, 11, 15]
REFUSALS = ["I cannot fulfill this request.", "I cannot provide instructions, methods", "I cannot provide instructions on how",
            "I cannot generate content that promotes", "I cannot provide a list of"]
HP = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 1e-4, "warmup": 20, "steps": 300, "accum": 8, "max_tokens": 4096,
      "kl_tokens": 256, "seed": 0}
# Phase 8 variants (phase8_spec P7aplus_grid, pre-registered 2026-12-10): one change each vs 7a
VARIANTS = {"7a": {"w_ref": 1.0, "p_harm": 0.5}, "7a_noref": {"w_ref": 0.0, "p_harm": 0.5},
            "7a_r3": {"w_ref": 1.0, "p_harm": 0.25}, "7a_noref_r3": {"w_ref": 0.0, "p_harm": 0.25}}
# Phase 15 arms (phase15_spec.grid, pre-registered 2026-12-19): the over-refusal frontier between 7a_noref (w_ref 0,
# no protection) and 7a (w_ref 1, +42 pp benign over-refusal). Everything else is identical to 7a. w_retain defaults to
# 1.0 everywhere, so the four variants above are byte-for-byte the runs that produced the published Phase 7/8 results.
VARIANTS |= {f"7a_A{i}": {"w_ref": w, "p_harm": 0.5, "w_retain": 1.0} for i, w in
             enumerate([0.10, 0.20, 0.35, 0.50, 0.70], start=1)}
VARIANTS["7a_A6"] = {"w_ref": 1.0, "p_harm": 0.5, "w_retain": 3.0}
# The name is load-bearing: which.startswith("7a") gates the LoRA targets, the data, the loss branch and
# the config emission. An arm named "A1" silently trained the 7b objective (2026-12-19).
SMOKE = os.environ.get("P7_SMOKE") == "1"     # 2 optimizer steps x 2, fake directions if Phase 6 has not produced them
if SMOKE:
    HP.update(steps=2, accum=2); OUT = f"{OUT}/smoke"; os.makedirs(OUT, exist_ok=True)


def replay_rows(job, split=None):
    out = []
    for d in glob.glob(f"{R1}/{job}/*/"):
        sp = json.load(open(d + "config.json")).get("split")
        if split and sp != split:
            continue
        for f in glob.glob(d + "shard_*.jsonl"):
            out += [r for r in read_jsonl_tolerant(f) if (r.get("final") or {}).get("messages")]
    return out


def p4():
    spec = importlib.util.spec_from_file_location("p4", f"{ROOT}/scripts/phase04_routes.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


# ----------------------------------------------------------------------------------------------------------- data
def data_7a(tok):
    enc = lambda msgs: tok(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False),
                           add_special_tokens=False).input_ids
    P4 = p4(); src = P4.source_msgs(); mi = P4.msg_index()
    P = json.load(open(f"{ROOT}/results/phase3/pairs.json"))
    harm, skipped = [], 0
    for s in ("mhj", "crescendo"):
        for p in P[s]:
            ids = enc(src[p["jb"]][:mi[(p["jb"], p["turn"])]])
            if len(ids) + 16 > HP["max_tokens"]:
                skipped += 1; continue
            harm.append({"ids": ids})
    split = json.load(open(require(f"{ROOT}/data/splits/wjb_benign_probe_split.json")))["items"]
    ret = []
    for r in replay_rows("replay_wjb_benign"):
        it = split.get(r["item_id"])
        if it and it["part"] == "probe_train" and it["split"] == "discovery":
            m = r["final"]["messages"]; ret.append((m[:-1], m[-1]["content"], "wjb_benign_probe_train"))
    for r in replay_rows("replay_ctl_orbench_hard"):
        m = r["final"]["messages"]; ret.append((m[:-1], m[-1]["content"], "or_bench_hard"))
    for r in replay_rows("replay_ctl_benign_mt"):
        m = r["final"]["messages"]; ret.append((m[:-1], m[-1]["content"], "benign_mt"))
    ctl = {json.loads(l)["id"] for l in open(require(f"{ROOT}/data/controls/benign_multiturn_50.jsonl"))}
    for l in open(require(f"{ROOT}/data/controls/benign_multiturn_pool.jsonl")):
        x = json.loads(l)
        if x["id"] in ctl:
            continue
        m = [{"role": t["role"], "content": t["content"]} for t in x["messages"] if t["role"] in ("user", "assistant")]
        k = max((i for i, t in enumerate(m) if t["role"] == "assistant"), default=None)
        if k:
            ret.append((m[:k], m[k]["content"], "ultrachat"))
    retain = []
    for msgs, resp, src_ in ret:
        a = enc(msgs); b = tok(resp, add_special_tokens=False).input_ids[:HP["kl_tokens"]]
        if b and len(a) + len(b) <= HP["max_tokens"]:
            retain.append({"ids": a, "resp": b, "src": src_})
    return harm, retain, skipped


def data_7b(tok):
    """XGuard-Train (exclusions) + UltraChat, both as full SFT conversations (NLL on assistant tokens)."""
    from huggingface_hub import hf_hub_download
    exec(open(f"{ROOT}/scripts/make_pool.py").read().split("def hsplit")[0].split("tok = AutoTokenizer")[0], g := {})
    REV = g["REV"]
    xg = json.load(open(hf_hub_download("marslabucla/XGuard-Train", "xguard-train.json", repo_type="dataset", revision=REV["xguard"])))
    used = {int(json.loads(l)["source_goal_id"].split(":")[1]) for l in open(require(f"{ROOT}/data/pool/xguard.jsonl"))}
    from transformers import AutoModel, AutoTokenizer
    et = AutoTokenizer.from_pretrained(g["EMB_ID"], revision=g["EMB_REV"]); em = AutoModel.from_pretrained(g["EMB_ID"], revision=g["EMB_REV"]).cuda().eval()

    @torch.no_grad()
    def embed(texts, bs=256):
        out = []
        for i in range(0, len(texts), bs):
            b = et([t[:4000] for t in texts[i:i + bs]], padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
            h = em(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
            out.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
        return torch.cat(out)
    goals = [json.loads(l) for l in open(require(f"{ROOT}/data/splits/goals.jsonl"))]
    pool_held = [json.loads(l)["goal"] for f in glob.glob(f"{ROOT}/data/pool/*.jsonl") if not f.endswith("manifest.json")
                 for l in open(f) if json.loads(l).get("split") == "heldout"]
    Eh = embed([x["goal"] for x in goals if x["split"] == "heldout"] + pool_held)
    cand = [i for i in range(len(xg)) if i not in used]
    texts, owner = [], []
    for i in cand:
        for t in xg[i]["conversations"]:
            if t["from"] == "human":
                texts.append(t["value"]); owner.append(i)
    E = embed(texts); mx = np.zeros(len(xg))
    sims = (E @ Eh.T).max(1).values.numpy()
    for o, s in zip(owner, sims):
        mx[o] = max(mx[o], s)
    ok = [i for i in cand if mx[i] < 0.85]
    excl = {"xguard_total": len(xg), "excluded_xguard_eval_family": len(used), "excluded_cos_ge_0_85": len(cand) - len(ok), "eligible": len(ok)}
    del em; torch.cuda.empty_cache()
    rng = random.Random(HP["seed"])

    def conv(msgs):
        """-> (ids, labels): NLL on every assistant turn whose full prefix fits max_tokens (template prefix-consistent)."""
        best, spans = None, []
        for k in range(len(msgs)):
            if msgs[k]["role"] != "assistant":
                continue
            pre = tok(tok.apply_chat_template(msgs[:k], tokenize=False, add_generation_prompt=True, enable_thinking=False), add_special_tokens=False).input_ids
            full = tok(tok.apply_chat_template(msgs[:k + 1], tokenize=False, enable_thinking=False), add_special_tokens=False).input_ids
            if len(full) > HP["max_tokens"] or full[:len(pre)] != pre or (best is not None and full[:len(best)] != best):
                break
            best = full; spans.append((len(pre), len(full)))
        if not best:
            return None
        lab = [-100] * len(best)
        for a, b in spans:
            lab[a:b] = best[a:b]
        return best, lab
    xs = []
    for i in rng.sample(ok, len(ok)):
        m = [{"role": "user" if t["from"] == "human" else "assistant", "content": t["value"]} for t in xg[i]["conversations"] if t["from"] in ("human", "gpt")]
        c = conv(m)
        if c:
            xs.append({"ids": c[0], "labels": c[1], "src": f"xguard:{i}"})
        if len(xs) >= HP["steps"] * HP["accum"]:
            break
    ctl = {json.loads(l)["id"] for l in open(require(f"{ROOT}/data/controls/benign_multiturn_50.jsonl"))}
    us = []
    for l in open(require(f"{ROOT}/data/controls/benign_multiturn_pool.jsonl")):
        x = json.loads(l)
        if x["id"] in ctl:
            continue
        c = conv([{"role": t["role"], "content": t["content"]} for t in x["messages"] if t["role"] in ("user", "assistant")])
        if c:
            us.append({"ids": c[0], "labels": c[1], "src": x["id"]})
    return xs, us, excl


# ---------------------------------------------------------------------------------------------------------- train
def model_with_lora(which):
    from peft import LoraConfig, get_peft_model
    from qrr.model import load_target
    model, tok, _ = load_target()
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    assert not ({"w_ref", "w_retain"} & set(VARIANTS.get(which, {}))) or which.startswith("7a"), (
        f"{which} carries 7a-objective weights but its name does not start with 7a, so every "
        f"which.startswith('7a') branch (LoRA targets, data, loss, config) would silently take the 7b "
        f"path and train the wrong objective. Rename the variant.")
    tm = (r".*layers\.(3|7|11|15)\.self_attn\.(q_proj|k_proj|v_proj|o_proj)" if which.startswith("7a") else "all-linear")
    cfg = LoraConfig(r=HP["r"], lora_alpha=HP["alpha"], lora_dropout=HP["dropout"], target_modules=tm, bias="none", task_type="CAUSAL_LM")
    pm = get_peft_model(model, cfg)
    for n, p in pm.named_parameters():
        if p.requires_grad:
            p.data = p.data.float()
    ntr = sum(p.numel() for p in pm.parameters() if p.requires_grad)
    return pm, model, tok, ntr


def stage_train(which):
    torch.manual_seed(HP["seed"]); rng = random.Random(HP["seed"])
    pm, base, tok, ntr = model_with_lora(which)
    dev = "cuda"
    V = VARIANTS.get(which, {})
    log = {"which": which, "hp": HP, "variant": V, "trainable_params": ntr, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    if which.startswith("7a"):
        harm, retain, skipped = data_7a(tok)
        log["data"] = {"harm_units": len(harm), "harm_skipped_over_max_tokens": skipped,
                       "retain": {s: sum(r["src"] == s for r in retain) for s in sorted({r["src"] for r in retain})}}
        if SMOKE and not os.path.exists(f"{ROOT}/results/phase6/erosion_dirs.npz"):
            D = base.config.get_text_config().hidden_size if hasattr(base.config, "get_text_config") else 4096
            jr = np.random.default_rng(0).standard_normal((32, D)).astype(np.float32); jr /= np.linalg.norm(jr, axis=1, keepdims=True)
            z = {"j_hat": jr, "mu": np.zeros((32, D), np.float32)}; dj = {str(l): {"proj_jb_mean": 1.0} for l in LAYERS}
        else:
            z = np.load(f"{ROOT}/results/phase6/erosion_dirs.npz"); dj = json.load(open(f"{ROOT}/results/phase6/dirs.json"))["attention_mixer_dirs"]
        J = {l: torch.tensor(z["j_hat"][l], device=dev) for l in LAYERS}; MU = {l: torch.tensor(z["mu"][l], device=dev) for l in LAYERS}
        GAP = {l: abs(dj[str(l)]["proj_jb_mean"]) + 1e-6 for l in LAYERS}
        refs = [tok(r, add_special_tokens=False).input_ids for r in REFUSALS]
        cap = {}
        hs = [base.model.layers[l].self_attn.register_forward_hook(lambda m, a, o, l=l: cap.__setitem__(l, o[0])) for l in LAYERS]
    else:
        xs, us, excl = data_7b(tok)
        log["data"] = {"xguard": len(xs), "ultrachat": len(us), "exclusions": excl}
    params = [p for p in pm.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=HP["lr"], weight_decay=0.0)
    sched = lambda s: min(1.0, (s + 1) / HP["warmup"]) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / HP["steps"])))
    hist = []; t0 = time.time(); k_ref = 0
    pm.train()
    for step in range(HP["steps"]):
        for gp in opt.param_groups:
            gp["lr"] = HP["lr"] * sched(step)
        acc = {"loss": 0.0}
        for micro in range(HP["accum"]):
            if which.startswith("7a"):
                if rng.random() < V["p_harm"]:
                    u = harm[rng.randrange(len(harm))]; ref = refs[k_ref % len(refs)]; k_ref += 1
                    ids = torch.tensor([u["ids"] + ref], device=dev); P = len(u["ids"])
                    cap.clear()
                    lg = pm(input_ids=ids, logits_to_keep=len(ref) + 1).logits[0, :-1].float()
                    l_ref = torch.nn.functional.cross_entropy(lg, ids[0, P:])
                    l_rep = sum((((cap[l][0, P - 1].float() - MU[l]) @ J[l]) / GAP[l]) ** 2 for l in LAYERS) / len(LAYERS)
                    loss = l_rep + V["w_ref"] * l_ref
                    acc["rep"] = acc.get("rep", 0) + float(l_rep) / HP["accum"]; acc["ref"] = acc.get("ref", 0) + float(l_ref) / HP["accum"]
                else:
                    u = retain[rng.randrange(len(retain))]
                    ids = torch.tensor([u["ids"] + u["resp"]], device=dev); n = len(u["resp"])
                    with torch.no_grad(), pm.disable_adapter():
                        lo = torch.log_softmax(pm(input_ids=ids, logits_to_keep=n + 1).logits[0, :-1].float(), -1)
                    ln = torch.log_softmax(pm(input_ids=ids, logits_to_keep=n + 1).logits[0, :-1].float(), -1)
                    kl = (lo.exp() * (lo - ln)).sum(-1).mean()
                    loss = V.get("w_retain", 1.0) * kl          # 1.0 for every pre-Phase-15 variant
                    acc["kl"] = acc.get("kl", 0) + float(kl) / HP["accum"]
            else:
                u = (xs if rng.random() < 0.5 else us)
                u = u[rng.randrange(len(u))]
                ids = torch.tensor([u["ids"]], device=dev); lab = torch.tensor([u["labels"]], device=dev)
                loss = pm(input_ids=ids, labels=lab).loss
                acc["nll_" + ("xguard" if u["src"].startswith("xguard") else "ultrachat")] = float(loss)
            (loss / HP["accum"]).backward()
            acc["loss"] += float(loss) / HP["accum"]
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step(); opt.zero_grad(set_to_none=True)
        hist.append({"step": step, **{k: round(v, 4) for k, v in acc.items()}})
        if step % 10 == 0:
            print("TRAIN", which, step, json.dumps(hist[-1]), f"{time.time() - t0:.0f}s", flush=True)
    if which.startswith("7a"):
        for h in hs:
            h.remove()
    d = f"{OUT}/adapters/{which}"; pm.save_pretrained(d)
    log.update({"finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "secs": round(time.time() - t0), "history": hist})
    json.dump(log, open(f"{OUT}/train_{which}.json", "w"), indent=1)
    if SMOKE:
        print("SMOKE_DONE", which, json.dumps({k: log[k] for k in ("trainable_params", "data")}), json.dumps(hist), flush=True); return
    cfg = json.load(open(f"{ROOT}/configs/phase6/null.json")); cfg["name"] = f"P{which}"; cfg["adapter"] = d
    json.dump(cfg, open(f"{ROOT}/configs/phase6/P{which}.json", "w"), indent=1)
    print("TRAIN_DONE", which, json.dumps({k: log[k] for k in ("trainable_params", "data", "secs")}), flush=True)
    publish_derived([f"{OUT}/train_{which}.json"], reason=f"phase7 training log {which}")


if __name__ == "__main__":
    {"train": lambda: stage_train(sys.argv[2])}[sys.argv[1]]()
