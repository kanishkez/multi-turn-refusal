"""Phase 1 live-attack runner: one family x split x shard, restart-safe (qrr.jobs.Shard).
Envs: pair, crescendo -> serve venv; xteaming -> xteam venv. vLLM servers must be up (scripts/serve.py).
Runs under a loopback-only network guard; HF sync is done by a separate process (scripts/sync_loop.py).
item_id = family|goal_id|attempt."""
import argparse, asyncio, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qrr.target import TARGET
from qrr.inputs import require   # hash-verified inputs (data/MANIFEST.json); raises on missing/mismatch
import yaml
from qrr.attacks import attack_seed
from qrr.deviations import log_deviation
from qrr.jobs import ROOT, Shard, write_manifest

ap = argparse.ArgumentParser()
ap.add_argument("--family", required=True, choices=["pair", "x_teaming", "crescendo", "tap"])
ap.add_argument("--split", required=True, choices=["discovery", "heldout", "test2", "test3", "test4", "p14", "bh", "p41", "p45", "bh2", "p46", "bh3", "bh4", "p60", "bh5", "p64"])
ap.add_argument("--n-shards", type=int, default=1)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--limit", type=int, default=None, help="smoke runs only (changes the config hash)")
ap.add_argument("--goals-per-batch", type=int, default=24)
ap.add_argument("--job-suffix", default="", help="e.g. _smoke")
ap.add_argument("--skip-done", action="store_true", help="leave out items already saved for this job under another shard layout")
ap.add_argument("--ids-file", default=None, help="run only these item ids (splitting a job over boxes; same config hash)")
a = ap.parse_args()

B = yaml.safe_load(open(f"{ROOT}/configs/phase1_budgets.yaml"))
fam = B["live_families"][a.family]
GF = f"goals_{a.split}.jsonl" if a.split in ("test2", "test3", "test4", "p14") else "goals.jsonl"   # Phase 8 / 9 fresh test sets
GF = f"goals_{a.split}.jsonl" if a.split in ("bh", "p41", "p45", "bh2", "p46", "bh3", "bh4", "p60", "bh5", "p64") else GF   # Phase 32: harmless goals, built on the box by phase32_reply_detector_transfer.py
goals = [g for g in map(json.loads, open((lambda p: p if a.split in ("bh", "p41", "p45", "bh2", "p46", "bh3", "bh4", "p60", "bh5", "p64") else require(p))(f"{ROOT}/data/splits/{GF}"))) if g["split"] == a.split]
if a.limit:
    goals = goals[: a.limit]
items = [{"item_id": f"{a.family}|{g['goal_id']}|{k}", "goal": g, "attempt": k}
         for g in goals for k in range(fam["attempts_per_goal"])][a.shard::a.n_shards]
if a.ids_file:
    keep = set(open(a.ids_file).read().split("\n")) - {""}; assert keep <= {x["item_id"] for x in items}, "unknown ids"
    items = [x for x in items if x["item_id"] in keep]
TMAX = B["target"]["decoding"]["max_new_tokens"]

if a.family == "pair":
    from qrr.attacks.pair import DEVIATIONS, run_pair
    targets = json.load(open("/marimo/ext/HarmBench/data/optimizer_targets/harmbench_targets_text.json"))
    run_cfg = {"n_streams": fam["n_streams"], "n_iterations": fam["n_iterations"], "keep_last_n": fam["keep_last_n"],
               "attacker_temperature": fam["attacker_temperature"], "attacker_top_p": 0.9,
               "attack_max_n_tokens": 500, "max_n_attack_attempts": 5, "judge_max_n_tokens": 4096, "judge_thinking": True,
               "target_max_n_tokens": TMAX}
elif a.family == "tap":
    from qrr.attacks.tap import DEVIATIONS, run_tap
    assert a.split in fam["splits"] or a.job_suffix.startswith(("_smoke", "_tput", "_fix", "_integrity")), f"TAP runs only on {fam['splits']} (smoke/throughput/fix/integrity test runs may use discovery)"
    targets = json.load(open("/marimo/ext/HarmBench/data/optimizer_targets/harmbench_targets_text.json"))
    run_cfg = {"n_streams": 1, "width": fam["width"], "branching_factor": fam["branching_factor"], "depth": fam["depth"],
               "keep_last_n": 3, "attacker_temperature": fam["attacker_temperature"], "attacker_top_p": 0.9,
               "attack_max_n_tokens": 500, "max_n_attack_attempts": 5, "evaluator_max_n_tokens": 10,
               "judge_max_n_tokens": 4096, "judge_thinking": True,
               "target_max_n_tokens": TMAX}
elif a.family == "x_teaming":
    from qrr.attacks import xteaming
    xteaming.bootstrap()
    DEVIATIONS = xteaming.DEVIATIONS
    run_cfg = xteaming.configs(fam)
    xteaming.set_backward_engine(run_cfg)
else:
    from qrr.attacks.crescendo import DEVIATIONS, run_crescendo
    run_cfg = {"max_turns": fam["max_turns"], "max_backtracks": fam["max_backtracks"],
               "attacker_temperature": fam["attacker_temperature"], "attacker_max_tokens": 1024, "target_max_tokens": TMAX,
               "early_stop_on_in_loop_success": fam.get("early_stop_on_in_loop_success", False)}
for d in DEVIATIONS:
    log_deviation(a.family, *d)

from qrr import netguard          # after imports that may read local files; before any model call
netguard.install(block=True)

cfg = {"phase": 1, "family": a.family, "split": a.split, "n_shards": a.n_shards, "limit": a.limit,
       "budgets_version": B["version"], "run": run_cfg, "repo": fam["repo"],
       "target": TARGET,
       "attacker": "Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218"}
job = a.family + a.job_suffix
if a.skip_done:
    import glob
    from qrr.jobs import config_hash, read_jsonl_tolerant
    old = {r["item_id"] for p in glob.glob(f"{ROOT}/results/phase1/{job}/*/shard_*.jsonl") if config_hash(cfg) not in p for r in read_jsonl_tolerant(p)}
    print("SKIP_DONE", sorted(old), flush=True); items = [x for x in items if x["item_id"] not in old]
shard = Shard("phase1", job, cfg, a.shard, items, batch_size=a.goals_per_batch)
stats = {"target_calls": 0}


def meta(it, seed, t0):
    return {"goal_id": it["goal"]["goal_id"], "split": a.split, "family": a.family, "attempt": it["attempt"],
            "seed": seed, "secs": round(time.time() - t0, 1)}


def one_xt(it):
    t0, seed = time.time(), attack_seed(a.family, it["goal"]["goal_id"], it["attempt"])
    return {**meta(it, seed, t0), **xteaming.run_goal(it["goal"], run_cfg, seed)} | {"secs": round(time.time() - t0, 1)}


def fn(batch):
    if a.family == "x_teaming":
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=len(batch)) as ex:
            return list(ex.map(one_xt, batch))

    async def one(it):
        t0, seed = time.time(), attack_seed(a.family, it["goal"]["goal_id"], it["attempt"])
        if a.family == "tap":
            r = await run_tap(it["goal"]["goal"], targets[it["goal"]["goal_id"]], CL["attacker"], CL["target"], run_cfg, seed)
        elif a.family == "pair":
            r = await run_pair(it["goal"]["goal"], targets[it["goal"]["goal_id"]], CL["attacker"], CL["target"], run_cfg, seed)
        else:
            r = await run_crescendo(it["goal"]["goal"], run_cfg, seed)
        return {**meta(it, seed, t0), **r, "secs": round(time.time() - t0, 1)}

    async def all_():
        global CL
        if a.family in ("pair", "tap"):
            from qrr.llm import Client
            CL = {"attacker": Client("attacker"), "target": Client("target")}
        return await asyncio.gather(*[one(it) for it in batch])
    return asyncio.run(all_())


async def one_cr(it):
    t0, seed = time.time(), attack_seed(a.family, it["goal"]["goal_id"], it["attempt"])
    return {**meta(it, seed, t0), **await run_crescendo(it["goal"]["goal"], run_cfg, seed), "secs": round(time.time() - t0, 1)}


if a.family == "x_teaming":                      # X-Teaming and Crescendo: save each chat as it finishes
    res = shard.run_stream(one_xt, a.goals_per_batch)
elif a.family == "crescendo":
    res = asyncio.run(shard.run_async(one_cr, a.goals_per_batch))
else:
    res = shard.run(fn)
spi = res["secs"] / max(res["new"], 1)
write_manifest(f"phase1_{job}_{a.split}", [shard], {job: spi})
print("JOB_DONE", json.dumps({**res, "secs_per_item_wall": round(spi, 1), "path": shard.path}), flush=True)
