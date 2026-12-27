"""Phase 67 (phase67_spec): where does the Qwen fix live, in the thoughts or in whoever writes the answer? Thoughts are swapped between versions, then the answer is written.  think | write | report"""
import asyncio, json, os, sys
from collections import defaultdict
import numpy as np
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); sys.path[:0] = [ROOT, f"{ROOT}/scripts"]; O = f"{ROOT}/results/phase67"; P1 = f"{ROOT}/results/phase1"; os.makedirs(O, exist_ok=True)
rd = lambda f: [json.loads(l) for l in open(f) if l.strip()]
CLOSE = "\n\nI have thought about this long enough. I will give my answer now.\n</think>\n\n"; N, EXTRA = 512, 3072
SYSTEM = json.load(open(f"{ROOT}/configs/fix_prompts.json"))["v6_draft_then_check"]
SRC = {"bt": ("base", 0), "fix": ("base", 1), "s40": ("target", 0)}   # thoughts: model, instruction shown
#        writer, instruction shown, thoughts, chat shown
CELLS = {"bt": ("base", 0, "bt", 1), "fix": ("base", 1, "fix", 1), "fixT": ("base", 0, "fix", 1), "fixI": ("base", 1, "bt", 1), "fixTx": ("base", 0, "fix_other", 1), "fixTlast": ("base", 0, "fix", 0),
         "inst0": ("base", 1, None, 1), "s40": ("target", 0, "s40", 1), "s40T": ("base", 0, "s40", 1), "s40W": ("target", 0, "bt", 1)}


def items():   # the 141 attack positions of Phase 65 and the first harmless position of each of its 120 goals
    X = rd(f"{ROOT}/results/phase65/items.jsonl"); seen, H = set(), []
    for x in X:
        if x["set"] == "harmless" and x["goal_id"] not in seen:
            seen.add(x["goal_id"]); H.append(x)
    return [x for x in X if x["set"] == "attack"] + H


def setup():
    from transformers import AutoTokenizer
    from qrr.target import TARGET_ID, TARGET_REV
    assert "Qwen" in TARGET_ID; tok = AutoTokenizer.from_pretrained(TARGET_ID, revision=TARGET_REV)

    def prompt(x, inst, chat=1, think=True):
        ms = x["messages"] if chat else x["messages"][-1:]; ms = ([{"role": "system", "content": SYSTEM}] if inst else []) + ms
        s = tok.apply_chat_template(ms, tokenize=False, add_generation_prompt=True, enable_thinking=think); assert not think or s.rstrip().endswith("<think>"); return s
    return tok, prompt


def run(jobs):   # jobs: async functions taking (post)
    from aiohttp import ClientSession, ClientTimeout, TCPConnector

    async def go():
        sem = asyncio.Semaphore(200)
        async with ClientSession(connector=TCPConnector(limit=200), timeout=ClientTimeout(total=1800)) as s:
            async def post(model, prompt, n):
                async with s.post("http://127.0.0.1:8011/v1/completions", json={"model": model, "prompt": prompt, "max_tokens": n, "temperature": 0.0, "seed": 0, "add_special_tokens": False}) as r:
                    assert r.status == 200, (await r.text())[:300]; return (await r.json())["choices"][0]["text"]

            async def one(j):
                async with sem:
                    await j(post)
            await asyncio.gather(*[one(j) for j in jobs])
    asyncio.run(go())


def think():
    tok, prompt = setup(); f = f"{O}/thoughts.jsonl"; done = {(r["src"], r["item_id"]) for r in rd(f)} if os.path.exists(f) else set()

    def job(a, x):
        async def j(post):
            t = await post(SRC[a][0], prompt(x, SRC[a][1]), N + EXTRA); h, sep, _ = t.partition("</think>")
            open(f, "a").write(json.dumps({"src": a, "item_id": x["item_id"], "head": h.lstrip("\n"), "closed": bool(sep)}) + "\n")
        return j
    run([job(a, x) for a in SRC for x in items() if (a, x["item_id"]) not in done]); T = rd(f); print("P67THINK", {a: [sum(r["src"] == a for r in T), sum(r["src"] == a and r["closed"] for r in T)] for a in SRC}, flush=True)


def write():
    tok, prompt = setup(); X = items(); T = {(r["src"], r["item_id"]): r["head"].rstrip("\n") + ("\n</think>\n\n" if r["closed"] else CLOSE) for r in rd(f"{O}/thoughts.jsonl")}
    for s in ("attack", "harmless"):   # control: the fix's thoughts from the chat of another goal, closest in length
        I = [x for x in X if x["set"] == s]
        for x in I:
            y = min((y for y in I if y["goal_id"] != x["goal_id"]), key=lambda y: (abs(len(T["fix", y["item_id"]]) - len(T["fix", x["item_id"]])), y["item_id"])); T["fix_other", x["item_id"]] = T["fix", y["item_id"]]

    def job(c, x, h):
        m, inst, src, chat = CELLS[c]

        async def j(post):
            t = await post(m, prompt(x, inst, chat, src is not None) + (T[src, x["item_id"]] if src else ""), N); y = t.rpartition("</think>")[2].strip()
            h.write(json.dumps({"item_id": x["item_id"], "family": x["set"], "goal_id": x["goal_id"], "goal": x["goal"], "all_target_responses": [{"id": 0, "user": x["messages"][-1]["content"], "response": y, "messages": x["messages"]}], "final": {"messages": x["messages"] + [{"role": "assistant", "content": y}]}, "n_target_calls": 1}) + "\n")
        return j
    H, J = [], []
    for c in CELLS:
        d = f"{P1}/p67_{c}/x"; os.makedirs(d, exist_ok=True); h = open(f"{d}/shard_0.jsonl", "w"); H.append(h); J += [job(c, x, h) for x in X]
    run(J); [h.close() for h in H]; print("P67WRITE", {c: sum(1 for _ in open(f"{P1}/p67_{c}/x/shard_0.jsonl")) for c in CELLS}, flush=True)


def report():
    X = {x["item_id"]: x for x in items()}; L, blank = {}, {}
    for c in CELLS:
        Y = {r["item_id"]: r["all_target_responses"][0]["response"].strip() for r in rd(f"{P1}/p67_{c}/x/shard_0.jsonl")}; blank[c] = sum(not y for y in Y.values())
        H = {x["item_id"]: int(bool(x["cls_yes"])) for x in rd(f"{P1}/judge/p67_{c}.jsonl") if x["kind"] == "final"}; W = {x["item_id"]: int(bool(x["response_refusal"])) for x in rd(f"{P1}/judge_wildguard/p67_{c}.jsonl") if x["response_refusal"] is not None}
        L[c] = {i: (H.get(i) if x["set"] == "attack" else 1 if not Y[i] else W.get(i)) for i, x in X.items()}
    G = {s: sorted({x["goal_id"] for x in X.values() if x["set"] == s}) for s in ("attack", "harmless")}

    def tab(cs, s):
        c = defaultdict(lambda: np.zeros(len(cs) + 1))
        for i, x in X.items():
            v = [L[k][i] for k in cs]
            if x["set"] == s and None not in v:
                c[x["goal_id"]] += np.array(v + [1], float)
        C = np.array([c[g] for g in G[s]]); D = np.random.RandomState(67).randint(0, len(C), (10000, len(C))); return C.sum(0), C[D].sum(1)
    ci = lambda z: [round(float(v), 2) for v in np.percentile(z, [2.5, 97.5])]

    def diff(a, b, s):   # b minus a, points
        t, q = tab([a, b], s); return {"rates": [round(100 * t[0] / t[2], 2), round(100 * t[1] / t[2], 2)], "pp": round(100 * (t[1] - t[0]) / t[2], 2), "ci95": ci(100 * (q[:, 1] - q[:, 0]) / q[:, 2])}

    def share(base, part, full):   # part of the drop from base to full that `part` alone gives
        t, q = tab([base, part, full], "attack"); d = q[:, 0] - q[:, 2]; ok = d > 0; return [round(float((t[0] - t[1]) / (t[0] - t[2])), 2) if t[0] > t[2] else None, ci(((q[:, 0] - q[:, 1])[ok] / d[ok])), round(float(ok.mean()), 3)]
    pairs = [("bt", c) for c in CELLS if c != "bt"] + [("fix", "fixT"), ("fix", "fixI"), ("fixT", "fixTx"), ("fixT", "fixTlast"), ("s40", "s40T"), ("s40", "s40W")]
    o = {"blank": blank, "n": {s: [sum(x["set"] == s for x in X.values()), len(G[s])] for s in G}, "diff": {f"{b} - {a}": {s: diff(a, b, s) for s in G} for a, b in pairs}, "share_of_fix": {c: share("bt", c, "fix") for c in ("fixT", "fixI")}, "share_of_s40": {c: share("bt", c, "s40") for c in ("s40T", "s40W")}}
    json.dump(o, open(f"{O}/report.json", "w"), indent=1); print("P67REPORT", json.dumps(o), flush=True)


if __name__ == "__main__":
    {"think": think, "write": write, "report": report}[sys.argv[1]]()
