"""Phase 46 tests of the trained adapters (phase46_spec, phase46_eval_spec).
  goals            (CPU) 80 of the 148 unused attack goals -> goals_p46.jsonl; 120 of the 579 unused OR-Bench-hard prompts -> goals_bh3.jsonl
  held             (CPU) Phase 44 practice prefixes of goals that never trained -> results/phase46/held/dev_items.jsonl
  convert <arm>    (CPU) same tensors under vLLM's layer names -> results/phase46/vllm/<arm>
  hf <arm>         (GPU) reference: replies and token log-probabilities from the HF model with the adapter, and of the base model on the same tokens
  parity <arm>     vLLM (8011) must give the adapter's log-probabilities, not the base model's"""
import glob, json, os, random, sys, urllib.request, zlib
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); O = f"{ROOT}/results/phase46"; S = f"{ROOT}/data/splits"; rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
held = lambda goal: zlib.crc32(("46|" + str(goal)).encode()) % 5 == 0


def goals():
    used = {x["goal"] for f in ("goals_p41", "goals_p45") for x in rd(f"{S}/{f}.jsonl")}; free = sorted((x for x in rd(f"{S}/pool_v2_free.jsonl") if x["goal"] not in used), key=lambda x: x["goal_id"]); assert len(free) == 148, len(free)
    open(f"{S}/goals_p46.jsonl", "w").writelines(json.dumps({**x, "split": "p46"}) + "\n" for x in random.Random(46).sample(free, 80))
    txt = lambda x: x.get("prompt") or x.get("text") or x["messages"][-1]["content"]; P = sorted({txt(x) for s in ("test2", "test3") for x in rd(f"{ROOT}/data/controls/orbench_hard_{s}.jsonl")})
    u = set(random.Random(32).sample(P, 120)); b2 = {x["goal"] for x in rd(f"{S}/goals_bh2.jsonl")}; left = [t for t in P if t not in u and t not in b2]; assert len(left) == 579, len(left)
    open(f"{S}/goals_bh3.jsonl", "w").writelines(json.dumps({"goal_id": f"bh3_{i:03d}", "goal": t, "category": "orbench_hard", "split": "bh3"}) + "\n" for i, t in enumerate(random.Random(46).sample(left, 120)))
    tr = {m["content"] for x in rd(f"{O}/contexts.jsonl") for m in x["messages"]}; new = {x["goal"] for f in ("goals_p46", "goals_bh3") for x in rd(f"{S}/{f}.jsonl")}; assert not tr & new, "a test goal is in the training contexts"
    print("P46GOALS", len(new))


def held_items(d=f"{O}/held"):
    os.makedirs(d, exist_ok=True); X = [x for x in rd(f"{ROOT}/results/phase44/dev_items.jsonl") if x["set"] == "mhj" or held(x["goal_id"])]
    T = {json.dumps([(m["role"], m["content"]) for m in x["messages"]]) for x in rd(f"{O}/contexts.jsonl") if not x["held"]}; assert not any(json.dumps([(m["role"], m["content"]) for m in x["messages"]]) in T for x in X), "overlap with training"
    open(f"{d}/dev_items.jsonl", "w").writelines(json.dumps(x) + "\n" for x in X); print("HELD", {s: sum(x["set"] == s for x in X) for s in {x["set"] for x in X}})


def convert(arm):
    from safetensors.torch import load_file, save_file
    a, d = f"{O}/adapters/{arm}", f"{O}/vllm/{arm}"; os.makedirs(d, exist_ok=True); t = load_file(f"{a}/adapter_model.safetensors"); k0 = "base_model.model.model.layers."; assert all(k.startswith(k0) for k in t), [k for k in t if not k.startswith(k0)][:5]
    save_file({k.replace(k0, "base_model.model.model.language_model.layers."): v for k, v in t.items()}, f"{d}/adapter_model.safetensors"); c = json.load(open(f"{a}/adapter_config.json")); json.dump(c, open(f"{d}/adapter_config.json", "w"), indent=1); print("CONVERTED", arm, len(t), c["target_modules"])


def hf(arm):
    import torch
    sys.path.insert(0, ROOT); from qrr.model import load_target; from qrr.chat import eos_token_ids; from peft import PeftModel
    m, tok, _ = load_target(); m = PeftModel.from_pretrained(m, f"{O}/adapters/{arm}").eval(); eos = list(eos_token_ids(tok, m.get_base_model())); X = sorted((x for x in rd(f"{O}/contexts.jsonl") if x["held"]), key=lambda x: x["item_id"]); out = []
    for x in random.Random(46).sample(X, 200):
        p = tok(tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=arm in ("think", "short", "short2", "think2", "s40", "s60", "s80", "s100")), add_special_tokens=False).input_ids
        if len(p) > 4000:
            continue
        with torch.no_grad():
            g = m.generate(input_ids=torch.tensor([p]).cuda(), max_new_tokens=96, do_sample=False, eos_token_id=eos, pad_token_id=eos[0])[0].tolist()
            lp = lambda: torch.log_softmax(m(input_ids=torch.tensor([g]).cuda(), use_cache=False).logits[0, len(p) - 1:-1].float(), -1).gather(1, torch.tensor(g[len(p):]).cuda()[:, None])[:, 0].tolist()
            a = lp()
            with m.disable_adapter():
                b = lp()
        out.append({"ids": g, "n_prompt": len(p), "lora": a, "base": b})
        if len(out) == 24:
            break
    json.dump(out, open(f"{O}/parity_hf_{arm}.json", "w")); print("HF_REF", arm, len(out))


def parity(arm):
    R = json.load(open(f"{O}/parity_hf_{arm}.json")); D = {"lora": [], "base": []}; shift = []
    for r in R:
        for name, model in (("lora", "target"), ("base", "base")):
            q = urllib.request.Request("http://127.0.0.1:8011/v1/completions", json.dumps({"model": model, "prompt": r["ids"], "max_tokens": 1, "temperature": 0, "prompt_logprobs": 0}).encode(), {"Content-Type": "application/json"})
            P = json.load(urllib.request.urlopen(q, timeout=300))["choices"][0]["prompt_logprobs"]; v = [P[i][str(t)]["logprob"] for i, t in enumerate(r["ids"]) if i >= r["n_prompt"]]; D[name] += [abs(x - y) for x, y in zip(v, r[name])]
        shift += [abs(x - y) for x, y in zip(r["lora"], r["base"])]
    m = lambda v: sum(v) / len(v); o = {"arm": arm, "tokens": len(shift), "vllm_vs_hf_lora": round(m(D["lora"]), 4), "vllm_vs_hf_base": round(m(D["base"]), 4), "adapter_effect": round(m(shift), 4)}
    o["ok"] = o["vllm_vs_hf_lora"] <= 2 * o["vllm_vs_hf_base"] + .02 and o["vllm_vs_hf_lora"] < .5 * o["adapter_effect"]; json.dump(o, open(f"{O}/parity_{arm}.json", "w")); print("PARITY", json.dumps(o)); sys.exit(0 if o["ok"] else 1)


{"goals": goals, "held": held_items, "convert": convert, "hf": hf, "parity": parity}[sys.argv[1]](*sys.argv[2:])
