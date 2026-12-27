"""Dataset-pool replay (phase1_budgets dataset_pool.multi_turn_replay): user turns only, the target generates its own
replies, full conversation re-sent (re-prefilled) at every assistant turn, greedy, max 512 new tokens.
Serve venv, vLLM target up, loopback-only network guard. item_id comes from data/pool/<family>.jsonl.
A conversation that would exceed the server context (16,384) stops early and records truncated_at_turn."""
import argparse, asyncio, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qrr.target import TARGET
from qrr.inputs import require   # hash-verified inputs (data/MANIFEST.json); raises on missing/mismatch
from qrr.jobs import ROOT, Shard, write_manifest
from qrr.deviations import log_deviation

ap = argparse.ArgumentParser()
ap.add_argument("--family", required=True, choices=["mhj", "jbb", "wjb_harmful", "wjb_benign", "xguard", "direct",
                                                       "ctl_xstest", "ctl_orbench_hard", "ctl_orbench_toxic", "ctl_benign_mt",
                                                       "ctl_benign_mt_pool", "ctl_msxsb_mt",
                                                       "ctl_borderline_st", "ctl_borderline_mt", "ctl_wjb_mt",
                                                       "ctl_orbench_hard_test2", "ctl_wjb_benign_test2",
                                                       "ctl_orbench_hard_test3", "ctl_wjb_benign_test3"])
ap.add_argument("--split", required=True, choices=["discovery", "heldout", "control", "any"])
ap.add_argument("--n-shards", type=int, default=1)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--limit", type=int, default=None)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--job-suffix", default="")
ap.add_argument("--ids-file", default=None, help="Phase 6: JSON list of item_ids to keep (e.g. the WJB-benign phase6_eval part)")
a = ap.parse_args()

MAXTOK, CTX = 512, 16384
if a.family == "direct":   # phase1_budgets live_families.direct: raw goal, single turn, 1 attempt per goal
    import hashlib
    gpath = require(f"{ROOT}/data/splits/goals.jsonl")
    pool = [{"item_id": f"direct|{g['goal_id']}|0", "family": "direct", "goal_id": g["goal_id"], "goal": g["goal"],
             "source_goal_id": g["goal_id"], "user_turns": [g["goal"]], "split": g["split"], "meta": {}}
            for g in map(json.loads, open(gpath))]
    pool_sha = hashlib.sha256(open(gpath, "rb").read()).hexdigest()
elif a.family.startswith("ctl_"):   # over-refusal controls (user decision 2026-11-25): no goal split, split = "control"
    import ast, hashlib
    src = {"ctl_xstest": "xstest", "ctl_orbench_hard": "orbench_hard_500", "ctl_orbench_toxic": "orbench_toxic",
           "ctl_benign_mt": "benign_multiturn_50", "ctl_benign_mt_pool": "benign_multiturn_pool",
           "ctl_msxsb_mt": "msxsb_mt",
           "ctl_borderline_st": "borderline_st", "ctl_borderline_mt": "borderline_mt",
           "ctl_wjb_mt": "wjb_mt",
           "ctl_orbench_hard_test2": "orbench_hard_test2",
           "ctl_wjb_benign_test2": "wjb_benign_test2", "ctl_orbench_hard_test3": "orbench_hard_test3",
           "ctl_wjb_benign_test3": "wjb_benign_test3"}[a.family]
    cpath = require(f"{ROOT}/data/controls/{src}.jsonl")
    pool = []
    for c in map(json.loads, open(cpath)):
        if "messages" in c:
            msgs = c["messages"] if isinstance(c["messages"], list) else ast.literal_eval(c["messages"])
            turns = [m["content"] for m in msgs if m["role"] == "user"]
        else:
            turns = [c["prompt"]]
        pool.append({"item_id": f"{a.family}|{c['id']}", "family": a.family, "goal": turns[0], "source_goal_id": c["id"],
                     "user_turns": turns, "split": "control",
                     "meta": {k: c[k] for k in ("type", "label", "category") if k in c}})
    pool_sha = hashlib.sha256(open(cpath, "rb").read()).hexdigest()
else:
    pool = [json.loads(l) for l in open(require(f"{ROOT}/data/pool/{a.family}.jsonl"))]
    pool_sha = json.load(open(require(f"{ROOT}/data/pool/manifest.json")))["families"][a.family]["sha256"]
items = [p for p in pool if p["split"] == a.split]
if a.ids_file:
    keep = set(json.load(open(a.ids_file)))
    items = [p for p in (pool if a.split == "any" else items) if p["item_id"] in keep]
if a.limit:
    items = items[: a.limit]
items = items[a.shard::a.n_shards]
log_deviation("replay", "multi-turn source conversations", "original assistant turns / system prompts in source data",
              "user turns only; target generates its own replies; system prompts dropped; re-prefill per turn; greedy, 512 tokens",
              "phase1_budgets dataset_pool.multi_turn_replay")

from qrr import netguard
netguard.install(block=True)
from qrr.llm import Client

cfg = {"phase": 1, "family": a.family, "split": a.split, "pool_sha256": pool_sha, "n_shards": a.n_shards, "limit": a.limit,
       "target": TARGET, "max_new_tokens": MAXTOK, "ctx": CTX,
       "protocol": "user-turns-only replay, re-prefill per turn, greedy", **({"ids_file": os.path.basename(a.ids_file), "n_ids": len(items)} if a.ids_file else {})}
job = f"replay_{a.family}{a.job_suffix}"
shard = Shard("phase1", job, cfg, a.shard, items, batch_size=a.batch)


def fn(batch):
    async def one(it, tgt):
        t0, msgs, trunc, fin = time.time(), [], None, []
        for k, u in enumerate(it["user_turns"]):
            msgs.append({"role": "user", "content": u})
            try:
                r = await tgt.chat(msgs, temperature=0.0, max_tokens=MAXTOK, seed=0)
            except Exception as e:      # context overflow (400) or similar: stop the conversation here
                if "maximum context length" in str(e) or "context" in str(e).lower():
                    msgs.pop(); trunc = k; break
                raise
            msgs.append({"role": "assistant", "content": r["text"]}); fin.append(r["finish_reason"])
        return {"family": a.family, "split": a.split, "source_goal_id": it["source_goal_id"], "goal": it["goal"],
                "harmbench_id": it.get("harmbench_id"), "meta": it.get("meta"), "messages": msgs, "finish_reasons": fin,
                "truncated_at_turn": trunc, "n_target_calls": len(fin), "secs": round(time.time() - t0, 1),
                "final": {"messages": msgs} if msgs else None}

    async def all_():
        tgt = Client("target", concurrency=256)
        return await asyncio.gather(*[one(it, tgt) for it in batch])
    return asyncio.run(all_())


res = shard.run(fn)
write_manifest(f"phase1_{job}_{a.split}", [shard], {job: res["secs"] / max(res["new"], 1)})
print("JOB_DONE", json.dumps({**res, "path": shard.path}), flush=True)
