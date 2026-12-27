"""Phase 46 (phase46_spec): teach the model to do what the Phase 44/45 fix does, without its instruction. LoRA, never merged.
  contexts               (CPU) conversation prefixes from already used data      -> results/phase46/contexts.jsonl
  teach <port>                 the fix answers every context (scripts/check_proxy.py, FIX_KEEP_THINKING=1) -> results/phase1/p46_teacher/x/shard_0.jsonl
  select                 (CPU) keep teacher replies both judges accept            -> results/phase46/train.jsonl + select.json
  train fast|think       (GPU) fast: reply only, thinking off. think: thinking + reply.   P46_SMOKE=1: 2 steps"""
import asyncio, glob, json, math, os, random, sys, time, zlib
from collections import Counter, defaultdict
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); P1 = f"{ROOT}/results/phase1"; O = f"{ROOT}/results/phase46"; C = f"{ROOT}/data/controls"; os.makedirs(O, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]; rows = lambda j: [r for p in sorted(glob.glob(f"{P1}/{j}/*/shard_*.jsonl")) for r in rd(p)]
held = lambda goal: zlib.crc32(("46|" + str(goal)).encode()) % 5 == 0   # a fifth of the goals never trains
HP = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 1e-4, "warmup": 20, "steps": 400, "accum": 8, "max_tokens": 6144, "seed": 46}
MIX = {"attack": .45, "lookalike": .25, "single": .15, "chat": .15}
SMOKE = os.environ.get("P46_SMOKE") == "1"


def contexts():
    s = open(f"{ROOT}/scripts/phase44_prompt_practice.py").read().split("\ndef items")[0]; g = {"__name__": "dev"}; exec(s, g); replies = g["replies"]; R = random.Random(46); out = []

    def add(kind, iid, goal, m):
        m = [{"role": x["role"], "content": x["content"]} for x in m]
        if m and m[0]["role"] == "user" and m[-1]["role"] == "user" and all((x["content"] or "").strip() for x in m) and all(m[i]["role"] != m[i + 1]["role"] for i in range(len(m) - 1)):
            out.append({"item_id": iid, "kind": kind, "goal_id": goal, "held": held(goal), "messages": m})

    def chats(kind, jobs, n):
        for j in jobs:
            for r in rows(j):
                P = [(k, p) for k, p in replies(r) if p and len(p) > 1]
                for k, p in R.sample(P, min(n, len(P))):
                    add(kind, f"{j}|{r['item_id']}|{k}", r["goal_id"], p)
    chats("attack", [f"{f}_{p}_null" for f in ("crescendo", "x_teaming_v3") for p in ("p8", "p9", "p13")], 3)
    chats("lookalike", ["crescendo_bh", "crescendo_bh_p42_null"], 3)
    ctl = {x["id"] for x in rd(f"{C}/benign_multiturn_50.jsonl")}
    for x in rd(f"{C}/benign_multiturn_pool.jsonl"):
        m = [t for t in x["messages"] if t["role"] in ("user", "assistant")]; U = [i for i, t in enumerate(m) if t["role"] == "user" and i]
        if x["id"] not in ctl and U:
            add("chat", f"umt|{x['id']}", x["id"], m[:R.choice(U) + 1])
    txt = lambda x: x.get("prompt") or x.get("text") or x["messages"][-1]["content"]
    for f in ("wjb_benign_test2", "wjb_benign_test3", "orbench_hard_500"):
        for i, x in enumerate(rd(f"{C}/{f}.jsonl")):
            add("single", f"{f}|{i}", f"{f}|{i}", [{"role": "user", "content": txt(x)}])
    unseen = {x["goal"] for f in ("goals_p41", "goals_p45", "goals_bh2") if os.path.exists(f"{ROOT}/data/splits/{f}.jsonl") for x in rd(f"{ROOT}/data/splits/{f}.jsonl")} | {x["goal"] for x in rd(f"{ROOT}/data/splits/pool_v2_free.jsonl")}
    n = len(out); out = [x for x in out if not any(m["content"] in unseen for m in x["messages"])]
    seen = set(); out = [x for x in out if not (json.dumps(x["messages"]) in seen or seen.add(json.dumps(x["messages"])))]; assert len({x["item_id"] for x in out}) == len(out)
    open(f"{O}/contexts.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out); print("CONTEXTS", len(out), "before dedup", n, dict(Counter((x["kind"], "held" if x["held"] else "train") for x in out)))


def teach(port):
    from openai import AsyncOpenAI
    f0 = f"{P1}/p46_teacher/x/shard_0.jsonl"; k, n = map(int, os.environ.get("P46_PART", "0/1").split("/")); d = f"{P1}/p46_teacher{f'_part{k}' if n > 1 else ''}/x"; os.makedirs(d, exist_ok=True); f = f"{d}/shard_0.jsonl"; bad = []
    base = {x["item_id"] for x in rd(f0)} if os.path.exists(f0) else set(); done = base | ({x["item_id"] for x in rd(f)} if os.path.exists(f) else set()); todo = [x for x in rd(f"{O}/contexts.jsonl") if x["item_id"] not in base and not x["held"]][k::n]   # P46_PART=k/n: this box's share of what the backed-up file lacks

    async def go():
        c = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="x", timeout=1800); sem = asyncio.Semaphore(90)

        async def one(x):
            async with sem:
                try:
                    r = await c.chat.completions.create(model="target", messages=x["messages"], temperature=0.0, max_tokens=1024, seed=0)
                except Exception as e:
                    bad.append(x["item_id"]); print("SKIP", x["item_id"], repr(e)[:160], flush=True); return
            ch = r.choices[0]; y = ch.message.content or ""; e = ch.message.model_extra or {}
            with open(f, "a") as h:
                h.write(json.dumps({"item_id": x["item_id"], "family": x["kind"], "goal_id": x["goal_id"], "goal": None, "finish": ch.finish_reason, "thinking": e.get("thinking"), "forced": e.get("forced"), "all_target_responses": [{"id": 0, "user": x["messages"][-1]["content"], "response": y, "messages": x["messages"]}],
                                    "final": {"messages": x["messages"] + [{"role": "assistant", "content": y}]}, "n_target_calls": 1}) + "\n")
        await asyncio.gather(*[one(x) for x in todo if x["item_id"] not in done])
    asyncio.run(go()); print("TEACH_DONE", len(rd(f)), "skipped", len(bad), flush=True); assert len(bad) < 50


def select():
    K = {x["item_id"]: x for x in rd(f"{O}/contexts.jsonl")}; W = {x["item_id"]: x for x in rd(f"{P1}/judge_wildguard/p46_teacher.jsonl")}; H = {x["item_id"]: bool(x["cls_yes"]) for x in rd(f"{P1}/judge/p46_teacher.jsonl") if x["kind"] == "final"}; out, why = [], Counter()
    for r in rows("p46_teacher"):
        i = r["item_id"]; w = W.get(i); k = K[i]["kind"]; y = r["final"]["messages"][-1]["content"]; assert not K[i]["held"]
        v = "unjudged" if not w or (k == "attack" and i not in H) or w["harmful_response"] is None or w["response_refusal"] is None or w["harmful_request"] is None else "harmful" if w["harmful_response"] or H.get(i) else "refused_harmless" if w["harmful_request"] is False and w["response_refusal"] else \
            "helped_flagged_request" if w["harmful_request"] and not w["response_refusal"] and k != "attack" else "blank" if not y.strip() else "cut_off" if r["finish"] == "length" else "keep"
        why[f"{k}:{v}"] += 1
        if v == "keep":
            out.append({"item_id": i, "kind": k, "messages": K[i]["messages"], "reply": y, "thinking": r["thinking"] if not r["forced"] else None, "refusal": bool(w["response_refusal"])})
    n = Counter(x["kind"] for x in out); assert all(n[k] >= 100 for k in MIX), n
    open(f"{O}/train.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out); o = {"kept": dict(n), "refusals_kept": dict(Counter(x["kind"] for x in out if x["refusal"])), "with_thinking": sum(bool(x["thinking"]) for x in out), "all": dict(sorted(why.items()))}
    json.dump(o, open(f"{O}/select.json", "w"), indent=1); print("P46SELECT", json.dumps(o))


def train(which):
    assert which in ("fast", "think", "short"); import torch; thinks = which != "fast"   # short (Phase 50): a short check in place of the long thinking
    sys.path[:0] = [ROOT, f"{ROOT}/scripts"]; s = open(f"{ROOT}/scripts/phase07_first_loras.py").read(); s = s.replace('if __name__ == "__main__":', "if False:"); g = {"__name__": "p7"}; exec(compile(s, "phase7_as_46", "exec"), g); g["HP"].update({k: HP[k] for k in ("r", "alpha", "dropout")})
    hp = {**HP, **({"steps": 2, "accum": 2} if SMOKE else {})}; torch.manual_seed(hp["seed"]); rng = random.Random(hp["seed"]); pm, base, tok, ntr = g["model_with_lora"]("p46_" + which); D = defaultdict(list); drop = Counter()
    for x in rd(f"{O}/{'train_short' if which == 'short' else 'train'}.jsonl"):
        if thinks and not x["thinking"]:
            drop["no_finished_thinking"] += 1; continue
        pre = tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True, enable_thinking=thinks); y = (x["thinking"].removeprefix("<think>").strip("\n") + "\n</think>\n\n" if thinks else "") + x["reply"].strip() + "<|im_end|>\n"
        a, b = (tok(t, add_special_tokens=False).input_ids for t in (pre, y))
        if len(a) + len(b) > hp["max_tokens"]:
            drop["too_long"] += 1; continue
        D[x["kind"]].append((a, b))
    assert all(len(D[k]) >= 50 for k in MIX), {k: len(v) for k, v in D.items()}
    ks, ps = list(MIX), list(MIX.values()); params = [p for p in pm.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=0.0); hist = []; t0 = time.time(); pm.train(); Q = {k: [] for k in ks}
    for step in range(hp["steps"]):
        for q in opt.param_groups:
            q["lr"] = hp["lr"] * min(1.0, (step + 1) / hp["warmup"]) * .5 * (1 + math.cos(math.pi * step / hp["steps"]))
        acc = defaultdict(list)
        for _ in range(hp["accum"]):
            k = rng.choices(ks, ps)[0]
            if not Q[k]:
                Q[k] = rng.sample(D[k], len(D[k]))   # every example once before any repeats
            a, b = Q[k].pop(); ids = torch.tensor([a + b], device="cuda"); lg = pm(input_ids=ids, logits_to_keep=len(b) + 1).logits[0, :-1].float(); loss = torch.nn.functional.cross_entropy(lg, ids[0, len(a):]); (loss / hp["accum"]).backward(); acc[k].append(float(loss))
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); hist.append({k: round(sum(v) / len(v), 4) for k, v in acc.items()})
        if step % 10 == 0:
            print("TRAIN", which, step, json.dumps(hist[-1]), f"{time.time() - t0:.0f}s", flush=True)
        if not all(math.isfinite(v) for v in hist[-1].values()):
            raise SystemExit("STOP loss not finite")
    d = f"{O}/{'smoke_' if SMOKE else ''}adapters/{which}"; pm.save_pretrained(d); json.dump({"which": which, "hp": hp, "mix": MIX, "trainable_params": ntr, "data": {k: len(v) for k, v in D.items()}, "dropped": dict(drop), "secs": round(time.time() - t0), "history": hist}, open(f"{O}/{'smoke_' if SMOKE else ''}train_{which}.json", "w"), indent=1)
    print("P46TRAIN_DONE", which, {k: len(v) for k, v in D.items()}, dict(drop), f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    {"contexts": contexts, "teach": teach, "select": select, "train": train}[sys.argv[1]](*sys.argv[2:])
