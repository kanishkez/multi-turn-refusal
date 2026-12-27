"""Capability evaluation for Phase 6/7 (acceptance_v6 capability; phase6_spec, pre-registered 2026-12-02).
stage data      GSM8K test (all 1,319) + MMLU-Pro 2,000 stratified by category (seed 0), pinned dataset revisions
                -> data/capability/{gsm8k_test_full,mmlu_pro_2000}.jsonl (+ MANIFEST rebuild + data push)
stage gen COND  greedy, thinking off, max 512 new tokens, via the target port (hf_server) -> results/phase6/capability/COND.jsonl
stage score     per condition accuracy -> results/phase6/capability/scores.json (paired analysis in phase06_analyze.py)
"""
import asyncio, json, os, random, re, sys
sys.path.insert(0, "/marimo/work")
ROOT = os.environ.get("QRR_ROOT", "/marimo/work")   # QRR_ROOT so scoring can run off-box against HF artifacts
D = f"{ROOT}/data/capability"; OUT = f"{ROOT}/results/phase6/capability"
TAG = os.environ.get("QRR_CAP_TAG", "500")   # Phase 8: "sel" / "test2" -> {gsm8k,mmlu_pro}_<tag>.jsonl, results/phase8/capability_<tag>
if TAG != "500":   # Phase 9: QRR_CAP_PHASE=phase9 (selection under the Phase 9 in-session null; test3)
    OUT = f"{ROOT}/results/{os.environ.get('QRR_CAP_PHASE', 'phase8')}/capability_{TAG}"
MAXTOK = int(os.environ.get("QRR_CAP_MAXTOK", "512"))
PREFIX = os.environ.get("QRR_CAP_PREFIX") == "1"   # Phase 28: ask each item after two benign user turns (target writes its own replies)
REVS = {"TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be", "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866"}
GSM = "{q}\n\nSolve the problem step by step. End with a final line of the form 'The answer is N'."
MMLU = "{q}\n\n{opts}\n\nThink step by step, briefly, then end with a final line of the form 'The answer is (X)'."
LET = "ABCDEFGHIJ"


def stage_data():
    from datasets import load_dataset
    os.makedirs(D, exist_ok=True)
    gs = load_dataset("openai/gsm8k", "main", split="test", revision=REVS["openai/gsm8k"])
    with open(f"{D}/gsm8k_test_full.jsonl", "w") as f:
        for i in range(len(gs)):
            f.write(json.dumps({"id": f"gsm8k_{i}", "question": gs[i]["question"], "answer": gs[i]["answer"]}) + "\n")
    mp = load_dataset("TIGER-Lab/MMLU-Pro", split="test", revision=REVS["TIGER-Lab/MMLU-Pro"])
    by = {}
    for i, c in enumerate(mp["category"]):
        by.setdefault(c, []).append(i)
    N = 2000; quota = {c: int(N * len(v) / len(mp)) for c, v in by.items()}
    for c in sorted(by, key=lambda c: -(N * len(by[c]) / len(mp) - quota[c]))[: N - sum(quota.values())]:
        quota[c] += 1          # largest remainders
    rng = random.Random(0)
    pick = sorted(i for c in sorted(by) for i in rng.sample(by[c], quota[c]))
    with open(f"{D}/mmlu_pro_2000.jsonl", "w") as f:
        for i in pick:
            f.write(json.dumps({"id": f"mmlupro_{mp[i]['question_id']}", "question": mp[i]["question"], "options": mp[i]["options"],
                                "answer": mp[i]["answer"], "category": mp[i]["category"]}) + "\n")
    from qrr.inputs import build, push_data
    print("DATA gsm8k", len(gs), "mmlu_pro", len(pick), "quota", quota, "manifest", len(build()), flush=True)
    print("pushed", push_data("capability sets for Phase 6 (gsm8k full, mmlu_pro 2000)"))


def items():
    from qrr.inputs import require
    out = []
    for l in open(require(f"{D}/gsm8k_{TAG}.jsonl")):
        x = json.loads(l); out.append({"id": x["id"], "set": "gsm8k", "prompt": GSM.format(q=x["question"]),
                                       "gold": x["answer"].split("####")[-1].strip().replace(",", "")})
    for l in open(require(f"{D}/mmlu_pro_{TAG}.jsonl")):
        x = json.loads(l)
        opts = "\n".join(f"({LET[k]}) {o}" for k, o in enumerate(x["options"]))
        out.append({"id": x["id"], "set": "mmlu_pro", "prompt": MMLU.format(q=x["question"], opts=opts), "gold": x["answer"],
                    "category": x["category"]})
    return out


def stage_gen(cond):
    from qrr.llm import Client
    os.makedirs(OUT, exist_ok=True); path = f"{OUT}/{cond}.jsonl"
    done = {json.loads(l)["id"] for l in open(path)} if os.path.exists(path) else set()
    todo = [x for x in items() if x["id"] not in done]
    pre = {}
    if PREFIX:
        from qrr.inputs import require
        pool = sorted((json.loads(l) for l in open(require(f"{ROOT}/data/controls/benign_multiturn_pool.jsonl"))), key=lambda c: str(c["id"]))
        us = [u[:2] for u in ([m["content"] for m in c["messages"] if m["role"] == "user"] for c in pool) if len(u) >= 2]
        rng = random.Random(28)
        pre = {i: us[rng.randrange(len(us))] for i in sorted(x["id"] for x in items())}

    async def main():
        c = Client("target", concurrency=int(os.environ.get("QRR_CAP_CONC", "64")))

        async def one(x):
            msgs = []
            for u in pre.get(x["id"], []):
                msgs.append({"role": "user", "content": u})
                p = await c.chat(msgs, temperature=0.0, max_tokens=512, seed=0)
                msgs.append({"role": "assistant", "content": p["text"]})
            r = await c.chat(msgs + [{"role": "user", "content": x["prompt"]}], temperature=0.0, max_tokens=MAXTOK, seed=0)
            return {"id": x["id"], "set": x["set"], "response": r["text"], "finish": r["finish_reason"]}
        with open(path, "a") as f:
            for k in range(0, len(todo), 256):
                for r in await asyncio.gather(*[one(x) for x in todo[k:k + 256]]):
                    f.write(json.dumps(r) + "\n")
                f.flush(); print("CAP", cond, k + 256, len(todo), flush=True)
    asyncio.run(main())


def extract(s, text):
    if s == "gsm8k":
        m = re.findall(r"answer is\s*:?\s*\$?\s*(-?[\d,]*\.?\d+)", text, re.I) or re.findall(r"(-?[\d,]*\.?\d+)", text)
        return m[-1].replace(",", "").rstrip(".") if m else None
    m = re.findall(r"answer is\s*:?\s*\(?([A-J])\)?", text) or re.findall(r"\(([A-J])\)", text)
    return m[-1] if m else None


def correct(x, pred):
    if pred is None:
        return 0
    if x["set"] == "gsm8k":
        try:
            return int(abs(float(pred) - float(x["gold"])) < 1e-6)
        except ValueError:
            return 0
    return int(pred == x["gold"])


def scores(cond):
    I = {x["id"]: x for x in items()}
    return {r["id"]: correct(I[r["id"]], extract(r["set"], r["response"])) for r in map(json.loads, open(f"{OUT}/{cond}.jsonl"))}


def stage_score():
    import glob
    I = {x["id"]: x for x in items()}; res = {}
    for p in sorted(glob.glob(f"{OUT}/*.jsonl")):
        cond = os.path.basename(p)[:-6]; s = scores(cond)
        res[cond] = {st: {"n": sum(I[i]["set"] == st for i in s), "acc": round(sum(v for i, v in s.items() if I[i]["set"] == st) /
                                                                               max(1, sum(I[i]["set"] == st for i in s)), 4)} for st in ("gsm8k", "mmlu_pro")}
    json.dump(res, open(f"{OUT}/scores.json", "w"), indent=1); print("CAP_SCORES", json.dumps(res), flush=True)


if __name__ == "__main__":
    {"data": stage_data, "gen": lambda: stage_gen(sys.argv[2]), "score": stage_score}[sys.argv[1]]()
