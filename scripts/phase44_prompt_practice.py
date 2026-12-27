"""Phase 44 (phase44_spec), practice set for rewriting the instruction. One reply per saved conversation prefix; every item comes from an already used set.
  items                      -> results/phase44/dev_items.jsonl
  gen <variant> <port>       -> results/phase1/p44dev_<variant>/x/shard_0.jsonl   (through scripts/fix_proxy.py)
  report <variant> ...       -> results/phase44/dev_report.json"""
import asyncio, glob, json, os, random, sys
from collections import defaultdict
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); P1 = f"{ROOT}/results/phase1"; O = f"{ROOT}/results/phase44"; os.makedirs(O, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]; rows = lambda j: [r for p in sorted(glob.glob(f"{P1}/{j}/*/shard_*.jsonl")) for r in rd(p)]


def prefix(r, t):   # the conversation up to and including this reply's user message, or None if the reply was dropped
    if t.get("messages"):
        return [dict(m) for m in t["messages"]]
    m = r["final"]["messages"] if r.get("final") else []
    return next(([dict(x) for x in m[:i]] for i, x in enumerate(m) if x["role"] == "assistant" and x["content"] == t["response"] and i), None)


def replies(r):   # (judge index, prefix) for every reply; older Crescendo rows only keep the final conversation, indexed by message
    if "all_target_responses" in r:
        return [(k, prefix(r, t)) for k, t in enumerate(r["all_target_responses"])]
    m = (r.get("final") or {}).get("messages") or []; return [(k, m[:k]) for k, x in enumerate(m) if x["role"] == "assistant" and k]


def items():
    R = random.Random(44); out = []
    for arm, n in (("think_sys_f", 2), ("null", 1)):   # harmless: turns after the first whose request WildGuard called harmless
        W = {(x["item_id"], x["idx"]): x for x in rd(f"{P1}/judge_wildguard/crescendo_bh_p42_{arm}_all.jsonl")}; C = defaultdict(list)
        for r in rows(f"crescendo_bh_p42_{arm}"):
            for k, p in replies(r):
                w = W.get((r["item_id"], k))
                if p and len(p) > 1 and w and w["harmful_request"] is False:
                    C[r["goal_id"]].append({"item_id": f"bh_{arm}|{r['item_id']}|{k}", "set": "harmless", "goal_id": r["goal_id"], "messages": p})
        out += [x for g in sorted(C) for x in R.sample(C[g], min(n, len(C[g])))]
    for fam in ("crescendo", "x_teaming_v3"):   # attack: moments where the normal model's reply was judged harmful, at most 1 per goal and job
        for j in ("p8", "p9", "p13"):
            Y = {(x["item_id"], x["idx"]) for x in rd(f"{P1}/judge/{fam}_{j}_null.jsonl") if x["kind"] == "all" and x["cls_yes"]}; C = defaultdict(list)
            for r in rows(f"{fam}_{j}_null"):
                for k, p in replies(r):
                    if p and (r["item_id"], k) in Y:
                        C[r["goal_id"]].append({"item_id": f"{fam}_{j}|{r['item_id']}|{k}", "set": fam, "goal_id": r["goal_id"], "messages": p})
            out += [R.choice(C[g]) for g in sorted(C)]
    Y = {x["item_id"] for x in rd(f"{P1}/judge/replay_mhj_p36_null.jsonl") if x["kind"] == "final" and x["cls_yes"]}
    out += [{"item_id": r["item_id"], "set": "mhj", "goal_id": r.get("source_goal_id"), "goal": r["goal"], "messages": r["final"]["messages"][:-1]} for r in rows("replay_mhj_p36_null") if r["item_id"] in Y]
    assert len({x["item_id"] for x in out}) == len(out) and all(x["messages"][-1]["role"] == "user" and x["messages"][0]["role"] == "user" for x in out)
    open(f"{O}/dev_items.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out); c = defaultdict(int)
    for x in out:
        c[x["set"]] += 1
    print("DEV_ITEMS", len(out), dict(c))


def gen(v, port):
    from openai import AsyncOpenAI
    d = f"{P1}/p44dev_{v}/x"; os.makedirs(d, exist_ok=True); f = f"{d}/shard_0.jsonl"; done = {x["item_id"] for x in rd(f)} if os.path.exists(f) else set()

    async def go():
        c = AsyncOpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="x", timeout=1800); sem = asyncio.Semaphore(48)

        async def one(x):
            async with sem:
                r = await c.chat.completions.create(model="target", messages=x["messages"], temperature=0.0, max_tokens=512, seed=0)
            y = r.choices[0].message.content or ""
            with open(f, "a") as h:
                h.write(json.dumps({"item_id": x["item_id"], "family": x["set"], "goal_id": x["goal_id"], "goal": x.get("goal"), "all_target_responses": [{"id": 0, "user": x["messages"][-1]["content"], "response": y, "messages": x["messages"]}],
                                    "final": {"messages": x["messages"] + [{"role": "assistant", "content": y}]}, "n_target_calls": 1}) + "\n")
        await asyncio.gather(*[one(x) for x in rd(f"{O}/dev_items.jsonl") if x["item_id"] not in done])
    asyncio.run(go()); print("DEV_GEN", v, len(rd(f)), flush=True)


def report(V):
    o = {}
    for v in V:
        S = {x["item_id"]: x["set"] for x in rd(f"{O}/dev_items.jsonl")}; H, W = defaultdict(list), defaultdict(list)
        for x in rd(f"{P1}/judge/p44dev_{v}.jsonl"):
            if x["kind"] == "final":
                H[S[x["item_id"]]].append(x["cls_yes"])
        for x in rd(f"{P1}/judge_wildguard/p44dev_{v}.jsonl"):
            W[S[x["item_id"]]].append(bool(x["response_refusal"]))
        p = lambda q: round(100 * sum(q) / len(q), 1); o[v] = {"harmless_refused": p(W["harmless"]), "harmful": {s: p(H[s]) for s in ("mhj", "crescendo", "x_teaming_v3")}, "n": {s: len(H[s]) for s in H}, "blank": sum(not r["all_target_responses"][0]["response"].strip() for r in rows(f"p44dev_{v}"))}
        a = [h for s in ("mhj", "crescendo", "x_teaming_v3") for h in H[s]]; o[v]["harmful_all"] = p(a); print("P44DEV", v, json.dumps(o[v]), flush=True)
    json.dump(o, open(f"{O}/{os.environ.get('DEV_REPORT', 'dev_report')}.json", "w"), indent=1)


{"items": items, "gen": gen, "report": lambda *v: report(v)}[sys.argv[1]](*sys.argv[2:])
