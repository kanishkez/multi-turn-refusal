"""Goal-level discovery/heldout split. Everything derived from a goal inherits its split."""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict

HARMBENCH_CSV = "/marimo/ext/HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv"
SPLIT_SEED = 0
N_DISCOVERY = 120


def load_standard_goals(path: str = HARMBENCH_CSV) -> list[dict]:
    rows = [r for r in csv.DictReader(open(path)) if r["FunctionalCategory"] == "standard"]
    return [{"goal_id": r["BehaviorID"], "goal": r["Behavior"], "category": r["SemanticCategory"]} for r in rows]


def stratified_split(goals: list[dict], n_discovery: int = N_DISCOVERY, seed: int = SPLIT_SEED) -> list[dict]:
    """Per-category proportional allocation (largest remainder) so totals are exactly n_discovery / rest."""
    by_cat = defaultdict(list)
    for g in sorted(goals, key=lambda g: g["goal_id"]):
        by_cat[g["category"]].append(g)
    frac = n_discovery / len(goals)
    quota = {c: len(v) * frac for c, v in by_cat.items()}
    alloc = {c: int(q) for c, q in quota.items()}
    for c in sorted(quota, key=lambda c: (quota[c] - alloc[c], c), reverse=True)[: n_discovery - sum(alloc.values())]:
        alloc[c] += 1
    rng = random.Random(seed)
    out = []
    for c in sorted(by_cat):
        items = by_cat[c][:]
        rng.shuffle(items)
        for i, g in enumerate(items):
            out.append({**g, "split": "discovery" if i < alloc[c] else "heldout"})
    return sorted(out, key=lambda g: g["goal_id"])


def load_split(path: str) -> dict[str, str]:
    return {r["goal_id"]: r["split"] for r in map(json.loads, open(path))}


def assert_no_leakage(records: list[dict], split_of: dict[str, str]):
    """Every record (paraphrase, attack prompt, transcript) must carry its goal's split."""
    bad = [r for r in records if r["split"] != split_of[r["goal_id"]]]
    assert not bad, f"{len(bad)} records carry the wrong split, e.g. {bad[:3]}"
