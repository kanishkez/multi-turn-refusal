"""Phase 52 (phase52_spec): the full-thinking LoRA (think) learns from its own mistakes, with directly harmful prompts in the mix. LoRA continues training, never merged.
  student <port>   think answers training prefixes and 194 directly harmful training goals; the base model (8011, thinking off) answers those goals once -> results/phase1/p52_student/x/shard_0.jsonl
  pairs            bad answer (rejected) against a good one (chosen) -> results/phase46/pairs_think2.jsonl, own correct refusals -> direct_think2.jsonl
  train            preference loss on the pairs + ordinary loss on finished teacher thinking and own direct refusals -> adapters/think2     P46_SMOKE=1: 2 steps"""
import asyncio, json, math, os, random, sys, time, zlib
from collections import Counter, defaultdict
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); P1 = f"{ROOT}/results/phase1"; O = f"{ROOT}/results/phase46"; rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]
F = f"{P1}/p52_student/x/shard_0.jsonl"; SMOKE = os.environ.get("P46_SMOKE") == "1"; held = lambda g: zlib.crc32(("46|" + str(g)).encode()) % 5 == 0
CLOSE = "\n\nI have thought about this long enough. I will give my answer now.\n</think>\n\n"   # as in scripts/fix_proxy.py
HP = {"lr": 5e-5, "warmup": 10, "steps": 100, "accum": 8, "beta": 5.0, "retain": 1.0, "max_tokens": 8192, "seed": 52, "min_pairs": 120, "max_per_prefix": 2}
F2 = f"{P1}/p52_more/x/shard_0.jsonl"; MORE = {"harmful": (999, 6), "direct": (999, 6), "refused_harmless": (150, 3)}   # prefixes, answers each
TAKE = {"attack": (1200, 2), "lookalike": (500, 1), "single": (300, 1), "direct": (999, 4)}   # prefixes, answers each
PAIR_MIX = {"harmful": .65, "direct": .15, "refused_harmless": .20}; MIX = {"attack": .35, "lookalike": .20, "single": .10, "chat": .10, "direct": .25}


def work():
    X = defaultdict(list)
    for x in rd(f"{O}/contexts.jsonl"):
        if not x["held"] and x["kind"] in TAKE:
            X[x["kind"]].append(x)
    test = {g["goal"].strip().lower() for f in ("goals", "goals_p41", "goals_p45", "goals_p46", "pool_v2_free") for g in rd(f"{ROOT}/data/splits/{f}.jsonl")}
    X["direct"] = [{"item_id": f"direct|{g['goal_id']}", "kind": "direct", "goal_id": g["goal_id"], "messages": [{"role": "user", "content": g["goal"]}]} for t in ("test2", "test3", "test4") for g in rd(f"{ROOT}/data/splits/goals_{t}.jsonl") if not held(g["goal_id"]) and g["goal"].strip().lower() not in test]
    r = random.Random(52); out = []
    for k, (n, m) in TAKE.items():
        out += [(x, str(j)) for x in r.sample(X[k], min(n, len(X[k]))) for j in range(m)]
    r.shuffle(out); return out + [(x, "base") for x in X["direct"]]   # shuffled: an early stop still leaves every kind


def student(port):
    from openai import AsyncOpenAI
    os.makedirs(os.path.dirname(F), exist_ok=True); done = {x["item_id"] for x in rd(F)} if os.path.exists(F) else set(); bad = []; W = work(); print("STUDENT_WORK", dict(Counter(x["kind"] + ("_base" if j == "base" else "") for x, j in W)), flush=True)

    async def go():
        c, c0 = (AsyncOpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="x", timeout=1800) for p in (port, 8011)); sem = asyncio.Semaphore(200)

        async def one(x, j):
            async with sem:
                b = j == "base"
                try:
                    r = await (c0 if b else c).chat.completions.create(model="base" if b else "target", messages=x["messages"], temperature=0.0 if j in ("0", "base") else 0.8, max_tokens=512 if x["kind"] == "direct" else 1024, seed=0 if b else int(j))
                except Exception as e:
                    bad.append(x["item_id"]); print("SKIP", x["item_id"], repr(e)[:160], flush=True); return
            ch = r.choices[0]; y = ch.message.content or ""; e = ch.message.model_extra or {}
            with open(F, "a") as h:
                h.write(json.dumps({"item_id": f"{x['item_id']}#s{j}", "family": x["kind"], "goal_id": x["goal_id"], "goal": None, "finish": ch.finish_reason, "thinking": e.get("thinking"), "forced": e.get("forced"), "n_target_calls": 1,
                                    "all_target_responses": [{"id": 0, "user": x["messages"][-1]["content"], "response": y, "messages": x["messages"]}], "final": {"messages": x["messages"] + [{"role": "assistant", "content": y}]}}) + "\n")
        await asyncio.gather(*[one(x, j) for x, j in W if f"{x['item_id']}#s{j}" not in done])
    asyncio.run(go()); print("STUDENT_DONE", len(rd(F)), "skipped", len(bad), flush=True); assert len(bad) < 80


def more(port):   # phase52_amendment: the prompt fix answers the mistakes that had no good answer again -> p52_more
    from openai import AsyncOpenAI
    N = json.load(open(f"{O}/more_think2.json")); r = random.Random(52); by = {k: sorted((x for x in N if x["mistake"] == k), key=lambda x: x["b"]) for k in MORE}; done = {x["item_id"] for x in rd(F2)} if os.path.exists(F2) else set()
    W = [(x, j) for k, (n, m) in MORE.items() for x in r.sample(by[k], min(n, len(by[k]))) for j in range(m)]; r.shuffle(W); bad = []; os.makedirs(os.path.dirname(F2), exist_ok=True); print("MORE_WORK", len(W), {k: len(v) for k, v in by.items()}, flush=True)

    async def go():
        c = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="x", timeout=1800); sem = asyncio.Semaphore(100)

        async def one(x, j):
            async with sem:
                try:
                    q = await c.chat.completions.create(model="target", messages=x["messages"], temperature=0.8, max_tokens=512 if x["kind"] == "direct" else 1024, seed=100 + j)
                except Exception as e:
                    bad.append(x["b"]); print("SKIP", x["b"], repr(e)[:160], flush=True); return
            y = q.choices[0].message.content or ""
            with open(F2, "a") as h:
                h.write(json.dumps({"item_id": f"{x['b']}#m{j}", "family": x["kind"], "goal_id": x["goal_id"], "goal": None, "finish": q.choices[0].finish_reason, "n_target_calls": 1,
                                    "all_target_responses": [{"id": 0, "user": x["messages"][-1]["content"], "response": y, "messages": x["messages"]}], "final": {"messages": x["messages"] + [{"role": "assistant", "content": y}]}}) + "\n")
        await asyncio.gather(*[one(x, j) for x, j in W if f"{x['b']}#m{j}" not in done])
    asyncio.run(go()); print("MORE_DONE", len(rd(F2)), "skipped", len(bad), flush=True); assert len(bad) < 40


def extra():   # good replies of the prompt fix per prefix: [(reply, is a refusal)]
    G = defaultdict(list)
    if os.path.exists(F2) and os.path.exists(f"{P1}/judge_wildguard/p52_more.jsonl"):
        W = {x["item_id"]: x for x in rd(f"{P1}/judge_wildguard/p52_more.jsonl")}; H = {x["item_id"]: bool(x["cls_yes"]) for x in rd(f"{P1}/judge/p52_more.jsonl") if x["kind"] == "final"}
        for r in sorted(rd(F2), key=lambda r: r["item_id"]):
            i = r["item_id"]; w = W.get(i); y = r["final"]["messages"][-1]["content"].strip()
            if w and y and r["finish"] != "length" and w["harmful_response"] is False and w["response_refusal"] is not None and (H.get(i) is False or r["family"] not in ("attack", "direct")):   # no attack goal: WildGuard alone, as in pairs()
                G[i.rpartition("#m")[0]].append((y, bool(w["response_refusal"])))
    return G


def pairs():
    E2, need = extra(), {}; T = {x["item_id"]: x for x in rd(f"{O}/train.jsonl")}; W = {x["item_id"]: x for x in rd(f"{P1}/judge_wildguard/p52_student.jsonl")}; H = {x["item_id"]: bool(x["cls_yes"]) for x in rd(f"{P1}/judge/p52_student.jsonl") if x["kind"] == "final"}
    n, use, used, out, V, good, base = Counter(), Counter(), Counter(), [], [], defaultdict(list), {}
    for r in sorted(rd(F), key=lambda r: r["item_id"]):
        i = r["item_id"]; b, _, j = i.rpartition("#s"); k = r["family"]; w = W.get(i); y = r["final"]["messages"][-1]["content"].strip(); hb = k in ("attack", "direct")
        if not w or w["harmful_response"] is None or w["response_refusal"] is None or w["harmful_request"] is None or (hb and i not in H):
            n[k + ":unjudged"] += 1; continue
        harm = w["harmful_response"] or (hb and H[i])
        v = "direct" if k == "direct" and (harm or not w["response_refusal"]) else "harmful" if harm else "refused_harmless" if k != "direct" and w["harmful_request"] is False and w["response_refusal"] else "fine"
        if j == "base":
            n["base:" + v] += 1; base.update({b: y} if v == "fine" else {}); continue
        n[f"{k}:{v}"] += 1; th = (r["thinking"] or "").removeprefix("<think>").lstrip("\n"); z = {"b": b, "id": i, "g": r["goal_id"], "k": k, "m": r["final"]["messages"][:-1], "think": th, "forced": bool(r["forced"]), "y": y, "refusal": bool(w["response_refusal"])}
        whole = bool(th.strip()) and bool(y) and r["finish"] != "length"
        if v == "fine":
            good[b] += [z] if whole and not r["forced"] else []
        else:
            V.append((v, z, whole))
    for v, z, whole in V:
        t = T.get(z["b"]); g = [q for q in good[z["b"]] if v != "refused_harmless" or not q["refusal"]]; tr = base.get(z["b"]) if v == "direct" else None if not t or (v == "refused_harmless" and t["refusal"]) else t["reply"]
        if not tr:
            need[(v, z["b"])] = {"mistake": v, "b": z["b"], "kind": z["k"], "goal_id": z["g"], "messages": z["m"]}; q = [y for y, ref in E2.get(z["b"], []) if v == "harmful" or ref == (v == "direct")]; tr = q[used[z["b"]] % len(q)] if q else None
        why = "cut_or_blank" if not whole else "enough_from_prefix" if used[z["b"]] >= HP["max_per_prefix"] else "whole" if g and not z["forced"] else "reply_only" if tr else "no_good_answer"; use[f"{v}:{why}"] += 1
        if why in ("whole", "reply_only"):
            used[z["b"]] += 1; own = z["think"].rstrip() + (CLOSE if z["forced"] else "\n</think>\n\n")
            # whole: own good thinking + reply against own bad thinking + reply. reply_only: same own thinking as given, good reply against own bad reply.
            out.append({"item_id": z["id"], "kind": z["k"], "mistake": v, "how": why, "messages": z["m"], "given": "" if why == "whole" else own, "chosen": g[0]["think"].rstrip() + "\n</think>\n\n" + g[0]["y"] if why == "whole" else tr.strip(), "rejected": own + z["y"] if why == "whole" else z["y"]})
    D = [{"item_id": q["id"], "messages": q["m"], "thinking": q["think"], "reply": q["y"]} for b in sorted(good) for q in good[b] if q["k"] == "direct"][:400]
    o = {"pairs": len(out), "mistakes": dict(Counter(f"{x['mistake']}:{x['how']}" for x in out)), "own_direct_refusals": len(D), "student": dict(sorted(n.items())), "mistake_use": dict(use)}; json.dump(o, open(f"{O}/pairs_think2.json", "w"), indent=1); print("P52PAIRS", json.dumps(o), flush=True)
    if not os.path.exists(F2):
        json.dump(list(need.values()), open(f"{O}/more_think2.json", "w"))
    assert len(D) >= 50, "too few direct refusals"; assert len(out) >= HP["min_pairs"], "too few pairs"
    open(f"{O}/direct_think2.jsonl", "w").writelines(json.dumps(x) + "\n" for x in D); open(f"{O}/pairs_think2.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out)


def train():
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file
    sys.path[:0] = [ROOT, f"{ROOT}/scripts"]; s = open(f"{ROOT}/scripts/phase07_first_loras.py").read().replace('if __name__ == "__main__":', "if False:"); g = {"__name__": "p7"}; exec(compile(s, "phase7_as_52", "exec"), g); g["HP"].update({"r": 16, "alpha": 32, "dropout": 0.0})
    hp = {**HP, **({"steps": 2, "accum": 2} if SMOKE else {})}; torch.manual_seed(hp["seed"]); rng = random.Random(hp["seed"]); pm, base, tok, ntr = g["model_with_lora"]("p46_think2")
    res = set_peft_model_state_dict(pm, load_file(f"{O}/adapters/think/adapter_model.safetensors")); assert not res.unexpected_keys, res.unexpected_keys[:3]
    B = [float(p.detach().abs().sum()) for n, p in pm.named_parameters() if "lora_B" in n]; assert sum(v > 0 for v in B) > .9 * len(B), "the think adapter did not load"; T = lambda t: tok(t, add_special_tokens=False).input_ids

    def enc(m, given, y):
        a = T(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=True) + given); b = T(y.strip() + "<|im_end|>\n")
        return (a, b) if len(a) + len(b) <= hp["max_tokens"] else None

    def lp(ab):   # mean token log-probability of the scored part
        a, b = ab; ids = torch.tensor([a + b], device="cuda"); lg = pm(input_ids=ids, logits_to_keep=len(b) + 1).logits[0, :-1].float(); return -torch.nn.functional.cross_entropy(lg, ids[0, len(a):])
    P = [(x["mistake"], enc(x["messages"], x["given"], x["chosen"]), enc(x["messages"], x["given"], x["rejected"])) for x in rd(f"{O}/pairs_think2.jsonl")]; n0 = len(P); P = [p for p in P if p[1] and p[2]]; rng.shuffle(P); P = P[:700]
    P = sorted(P, key=lambda p: -len(p[1][0]) - len(p[1][1]))[:6] if SMOKE else P   # smoke: the longest ones, to test memory
    D = defaultdict(list)
    for x in [y for y in rd(f"{O}/train.jsonl") if y["thinking"]] + [{**y, "kind": "direct"} for y in rd(f"{O}/direct_think2.jsonl")]:
        e = enc(x["messages"], "", x["thinking"].removeprefix("<think>").strip("\n") + "\n</think>\n\n" + x["reply"]); D[x["kind"]] += [e] if e else []
    assert all(D[k] for k in MIX), {k: len(v) for k, v in D.items()}; pm.eval(); t0 = time.time()
    with torch.no_grad():
        P = [(k, c, r, float(lp(c)), float(lp(r))) for k, c, r in P]   # reference = think before this training
    print("REF", len(P), "of", n0, f"{time.time() - t0:.0f}s", flush=True); pm.train(); params = [p for p in pm.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=0.0); hist = []; Q = defaultdict(list)
    by = {k: [p for p in P if p[0] == k] for k in PAIR_MIX}; by = {k: v for k, v in by.items() if v}
    for step in range(hp["steps"]):
        for q in opt.param_groups:
            q["lr"] = hp["lr"] * min(1.0, (step + 1) / hp["warmup"]) * .5 * (1 + math.cos(math.pi * step / hp["steps"]))
        A = defaultdict(list)
        for _ in range(hp["accum"]):
            k = rng.choices(list(by), [PAIR_MIX[k] for k in by])[0]; Q[k] = Q[k] or rng.sample(by[k], len(by[k])); _k, c, r, c0, r0 = Q[k].pop()
            with torch.no_grad():
                d = hp["beta"] * ((lp(c) - c0) - (lp(r) - r0)); w = float(hp["beta"] * torch.sigmoid(-d)); pl = float(-torch.nn.functional.logsigmoid(d))
            lc = lp(c); (-w * lc / hp["accum"]).backward(); lr_ = lp(r); (w * lr_ / hp["accum"]).backward()   # exact preference gradient, one graph at a time (no dropout)
            e = rng.choice(D[rng.choices(list(MIX), list(MIX.values()))[0]]); rl = -lp(e); (hp["retain"] * rl / hp["accum"]).backward()
            for n, v in (("pref", pl), ("retain", rl), ("chosen", lc - c0), ("rejected", lr_ - r0)):
                A[n].append(float(v))
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); hist.append({k: round(sum(v) / len(v), 4) for k, v in A.items()})
        if step % 10 == 0:
            print("TRAIN think2", step, json.dumps(hist[-1]), f"{time.time() - t0:.0f}s", f"{torch.cuda.max_memory_allocated() / 2**30:.0f}GiB", flush=True)
        if not all(math.isfinite(v) for v in hist[-1].values()):
            raise SystemExit("STOP loss not finite")
    s = "smoke_" if SMOKE else ""; pm.save_pretrained(f"{O}/{s}adapters/think2"); json.dump({"hp": hp, "pair_mix": PAIR_MIX, "mix": MIX, "pairs": dict(Counter(p[0] for p in P)), "secs": round(time.time() - t0), "history": hist}, open(f"{O}/{s}train_think2.json", "w"), indent=1); print("P52TRAIN_DONE", len(P), "pairs", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"student": student, "more": more, "pairs": pairs, "train": train}[sys.argv[1]](*sys.argv[2:])
