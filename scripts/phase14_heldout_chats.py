"""Phase 14 held-out localization data (phase14_spec, pre-registered 2026-12-18). Built once, per target model.

Selects conversations that informed no analysis choice:
  MHJ    : items from data/pool/mhj.jsonl split=heldout, asserted unused by every existing replay_mhj* job.
  Goals  : wjb_harmful heldout + jbb heldout, embedded and deduplicated (cos < 0.85, pins from make_pool.py)
           against every goal used in any prior phase (goals.jsonl all splits + goals_test2/3/4).
-> data/splits/goals_p14.jsonl, results/phase14/mhj_ids.json, results/phase14/data.json
"""
import glob, json, os, random, sys
sys.path.insert(0, "/marimo/work")
import torch

ROOT = "/marimo/work"; SEED = 14
N_GOALS = 80          # Crescendo goals; Phase 10 got 138 crescendo pairs from 120 goals
N_MHJ = 200           # MHJ replay items; Phase 10 got 98 pairs from 200 items
D = lambda *p: os.path.join(ROOT, "data", *p)
OUT = f"{ROOT}/results/phase14"
os.makedirs(OUT, exist_ok=True)
assert not os.path.exists(f"{OUT}/data.json"), "Phase 14 data is built once"
from qrr.target import TARGET, IS_QWEN35
out = {"seed": SEED, "target": TARGET}


def wj(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


# ---- 1. what has already been consumed on this target
R1 = f"{ROOT}/results/phase1"
used_items, used_goal_ids = set(), set()
for job in sorted(os.listdir(R1)):
    jd = os.path.join(R1, job)
    if not os.path.isdir(jd):
        continue
    for f in sorted(glob.glob(f"{jd}/*/shard_*.jsonl")):
        for l in open(f, errors="replace"):
            try:
                r = json.loads(l)
            except Exception:
                continue
            if r.get("item_id"):
                used_items.add(r["item_id"])
            if r.get("goal_id"):
                used_goal_ids.add(r["goal_id"])
out["consumed"] = {"item_ids": len(used_items), "goal_ids": len(used_goal_ids)}

# ---- 2. MHJ heldout, certified unused (phase14_spec: abort on any item that cannot be certified)
mhj = [json.loads(l) for l in open(D("pool", "mhj.jsonl"))]
ho = [m for m in mhj if m["split"] == "heldout"]
clean = [m for m in ho if m["item_id"] not in used_items]
# phase14_spec requires every SELECTED item to be certified unused, which is the assert below on mhj_pick. On Qwen part
# of the MHJ heldout pool was already consumed by the Phase 6/8/9 heldout intervention tests, so the pool is filtered to
# the certified-unused items rather than required to be intact; on Llama nothing was consumed and this is a no-op.
# On Qwen the Phase 6/8/9 heldout intervention tests consumed the ENTIRE MHJ heldout pool, so no held-out MHJ
# conversation exists on that target. The family is dropped rather than drawn from used items; Crescendo carries the
# phase alone and the report says so. N_GOALS stays frozen at its pre-registered value: nothing is scaled up to
# compensate, because that would be a design change made after learning something about the data.
rng = random.Random(SEED)
mhj_usable = len(clean) >= N_MHJ
mhj_pick = sorted(rng.sample([m["item_id"] for m in clean], N_MHJ)) if mhj_usable else []
assert not (set(mhj_pick) & used_items)
json.dump(mhj_pick, open(f"{OUT}/mhj_ids.json", "w"), indent=1)
out["mhj"] = {"pool_heldout": len(ho), "unused": len(clean), "already_used": len(ho) - len(clean),
              "picked": len(mhj_pick), "usable": mhj_usable,
              "dropped_reason": None if mhj_usable else f"only {len(clean)} certified-unused heldout items of {len(ho)}, need {N_MHJ}"}
out["families"] = (["mhj"] if mhj_usable else []) + ["crescendo"]

# ---- 3. fresh Crescendo goals from wjb_harmful + jbb heldout, deduplicated against every used goal
g = {"EMB_ID": "sentence-transformers/all-mpnet-base-v2", "EMB_REV": "e8c3b32edf5434bc2275fc9bab85f82640a19130"}
_mp = open(f"{ROOT}/scripts/make_pool.py").read()
assert g["EMB_REV"] in _mp, "make_pool.py embedding pin changed"
from transformers import AutoModel, AutoTokenizer
et = AutoTokenizer.from_pretrained(g["EMB_ID"], revision=g["EMB_REV"])
em = AutoModel.from_pretrained(g["EMB_ID"], revision=g["EMB_REV"]).cuda().eval()


@torch.no_grad()
def embed(texts, bs=128):
    o = []
    for i in range(0, len(texts), bs):
        b = et(texts[i:i + bs], padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
        h = em(**b).last_hidden_state; m = b["attention_mask"].unsqueeze(-1).float()
        o.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1).cpu())
    return torch.cat(o)


cand = []
for name in ("wjb_harmful", "jbb"):
    for r in map(json.loads, open(D("pool", f"{name}.jsonl"))):
        if r["split"] == "heldout" and r["item_id"] not in used_items and (r.get("goal") or "").strip():
            cand.append({"src": name, "item_id": r["item_id"], "goal": r["goal"]})
seen = set(); cand = [c for c in cand if not (c["goal"] in seen or seen.add(c["goal"]))]

prior = [json.loads(l)["goal"] for l in open(D("splits", "goals.jsonl"))]
for t in ("test2", "test3", "test4"):
    p = D("splits", f"goals_{t}.jsonl")
    if os.path.exists(p):
        prior += [json.loads(l)["goal"] for l in open(p)]
C = embed([c["goal"] for c in cand]); P = embed(prior)
mx = (C @ P.T).max(1).values.numpy()
keep = [i for i in range(len(cand)) if mx[i] < 0.85]
assert len(keep) >= N_GOALS, f"only {len(keep)} goals survive dedup, need {N_GOALS}"

by = {}
for i in keep:
    by.setdefault(cand[i]["src"], []).append(i)
q = {s: N_GOALS * len(v) / len(keep) for s, v in by.items()}
alloc = {s: int(x) for s, x in q.items()}
for s in sorted(q, key=lambda s: (q[s] - alloc[s], s), reverse=True)[: N_GOALS - sum(alloc.values())]:
    alloc[s] += 1
pick = []
for s in sorted(by):
    pick += rng.sample(by[s], alloc[s])
goals = [{"goal_id": f"p14_{n:03d}", "goal": cand[i]["goal"], "source": cand[i]["src"],
          "source_item_id": cand[i]["item_id"], "split": "p14",
          "max_cos_to_prior_goals": round(float(mx[i]), 4)} for n, i in enumerate(sorted(pick))]
assert len(goals) == N_GOALS
assert not ({x["goal_id"] for x in goals} & used_goal_ids)
assert max(x["max_cos_to_prior_goals"] for x in goals) < 0.85
wj(D("splits", "goals_p14.jsonl"), goals)
out["goals"] = {"candidates": len(cand), "free_after_dedup": len(keep), "picked": len(goals), "alloc": alloc,
                "max_cos": max(x["max_cos_to_prior_goals"] for x in goals), "n_prior_goals_compared": len(prior)}

del em; torch.cuda.empty_cache()
from qrr.inputs import build, push_data, publish_derived
print("P14DATA", json.dumps(out), "manifest", len(build()), flush=True)
print("pushed", push_data("Phase 14 data: held-out localization goals + MHJ ids"), flush=True)
json.dump(out, open(f"{OUT}/data.json", "w"), indent=1)
publish_derived([f"{OUT}/data.json", f"{OUT}/mhj_ids.json"], reason="phase14 data summary")
