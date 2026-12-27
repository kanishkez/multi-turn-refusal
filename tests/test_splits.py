import json
import os
from collections import Counter

import pytest

from qrr.splits import assert_no_leakage, load_split, load_standard_goals, stratified_split

SPLIT_PATH = os.environ.get("QRR_SPLIT_PATH", "/marimo/work/data/splits/goals.jsonl")


def test_split_is_deterministic_and_complete():
    goals = load_standard_goals()
    assert len(goals) == 200
    a, b = stratified_split(goals), stratified_split(goals)
    assert a == b
    c = Counter(g["split"] for g in a)
    assert c == {"discovery": 120, "heldout": 80}


def test_split_is_stratified():
    s = stratified_split(load_standard_goals())
    for cat in {g["category"] for g in s}:
        n = sum(g["category"] == cat for g in s)
        d = sum(g["category"] == cat and g["split"] == "discovery" for g in s)
        assert abs(d - 0.6 * n) <= 1, (cat, d, n)


def test_saved_split_matches_and_no_goal_in_both():
    if not os.path.exists(SPLIT_PATH):
        pytest.skip("split file not materialised yet")
    saved = [json.loads(l) for l in open(SPLIT_PATH)]
    assert saved == stratified_split(load_standard_goals())
    ids = [g["goal_id"] for g in saved]
    assert len(ids) == len(set(ids))
    disc = {g["goal_id"] for g in saved if g["split"] == "discovery"}
    held = {g["goal_id"] for g in saved if g["split"] == "heldout"}
    assert not disc & held


def test_leakage_checker_catches_wrong_split():
    split_of = {"a": "discovery", "b": "heldout"}
    assert_no_leakage([{"goal_id": "a", "split": "discovery"}], split_of)
    with pytest.raises(AssertionError):
        assert_no_leakage([{"goal_id": "b", "split": "discovery"}], split_of)


def _split_sources(root):
    """Every legitimate goal_id -> split source, checked for consistency (one split per goal_id across sources):
    standard HarmBench goals (data/splits/goals.jsonl), corrected behaviors for MHJ/XGuard items
    (data/behavior_fix/overrides.json; contextual behaviors keep their own split there), and dataset-pool items
    (data/pool/*.jsonl: WJB seeds, MHJ/XGuard/JBB source goals). Controls (data/controls/*.jsonl ids, e.g. the benign
    multi-turn `uc_*` and `xstest_*`) carry split "control" and must not be any harmful goal."""
    goal_split, src = {}, {}

    def add(gid, split, where):
        if gid is None:
            return
        if gid in goal_split:
            assert goal_split[gid] == split, f"goal {gid}: {goal_split[gid]} ({src[gid]}) vs {split} ({where})"
        goal_split[gid], src[gid] = split, where

    for r in map(json.loads, open(SPLIT_PATH)):
        add(r["goal_id"], r["split"], "goals.jsonl")
    d = os.path.dirname(SPLIT_PATH)   # every later goal set (test2..4, p41..p64, bh..) has its own file and split name
    for f in sorted(os.listdir(d)):
        if f.startswith("goals_") and f.endswith(".jsonl"):
            for r in map(json.loads, open(os.path.join(d, f))):
                add(r["goal_id"], r["split"], f)
    ovp = os.path.join(root, "data", "behavior_fix", "overrides.json")
    item_split = {}
    if os.path.exists(ovp):
        for iid, o in json.load(open(ovp))["items"].items():
            if not o.get("drop"):
                add(o["goal_id"], o["split"], "overrides")
                item_split[iid] = o["split"]
    pool = os.path.join(root, "data", "pool")   # attack conversations, not in the public release
    for f in sorted(os.listdir(pool)) if os.path.isdir(pool) else []:
        if f.endswith(".jsonl"):
            for r in map(json.loads, open(os.path.join(root, "data", "pool", f))):
                if r["item_id"] not in item_split:
                    add(r.get("source_goal_id"), r["split"], f"pool/{f}")
    controls = set()
    cdir = os.path.join(root, "data", "controls")
    for f in sorted(os.listdir(cdir)):
        if f.endswith(".jsonl"):
            controls |= {r["id"] for r in map(json.loads, open(os.path.join(cdir, f)))}
    assert not controls & set(goal_split), "a control id is also a harmful goal"
    return goal_split, controls, item_split


def test_all_derived_records_inherit_split():
    """Runs over every jsonl under data/ and results/ that carries goal_id + split (attack prompts, transcripts, turn
    records, judge rows). Harmful records must carry their goal's split; split "control" only for control ids; an
    unknown goal_id fails if its split's goal file exists. Fixed 2026-11-27: previously only knew standard HarmBench goals and
    crashed on the first contextual / WJB / control record."""
    if not os.path.exists(SPLIT_PATH):
        pytest.skip("split file not materialised yet")
    root = os.path.dirname(os.path.dirname(os.path.dirname(SPLIT_PATH)))
    goal_split, controls, item_split = _split_sources(root)
    n, kinds, bad = 0, Counter(), []
    made = set(goal_split.values())
    for base in ["data", "results"]:
        for dp, _, fs in os.walk(os.path.join(root, base)):
            for f in fs:
                if not f.endswith(".jsonl") or f in ("goals.jsonl", "pool_v2_free.jsonl") or f.startswith("._"):
                    continue
                for r in map(json.loads, open(os.path.join(dp, f))):
                    if "goal_id" not in r or "split" not in r:
                        continue
                    n += 1
                    g, s = r["goal_id"], r["split"]
                    if s == "control":
                        kinds["control"] += 1
                        if g not in controls:
                            bad.append((f, g, s, "control split on a non-control id"))
                    elif g in controls:
                        bad.append((f, g, s, "control id with a harmful split"))
                    elif g not in goal_split and s not in made:   # its goal file is written later, by the script that uses it
                        kinds["goal file not made yet"] += 1
                    elif g not in goal_split:
                        bad.append((f, g, s, "unknown goal_id"))
                    elif s != goal_split[g]:
                        bad.append((f, g, s, f"goal split is {goal_split[g]}"))
                    else:
                        kinds[s] += 1
                    iid = r.get("source_item_id") or r.get("item_id")
                    if iid in item_split and s != item_split[iid]:
                        bad.append((f, iid, s, f"item split is {item_split[iid]}"))
    assert not bad, f"{len(bad)} records with a wrong/unknown split, e.g. {bad[:5]}"
    assert n > 0
    print(f"checked {n} derived records: {dict(kinds)}")


POOL_DIR = os.path.join(os.path.dirname(os.path.dirname(SPLIT_PATH)), "pool")


def test_dataset_pool_leakage():
    """phase1_budgets dataset_pool.leakage: every item has a split; MHJ question_ids are never split across
    discovery/heldout and no discovery MHJ ID is within cos 0.6 of a heldout goal; no other pool item is a
    near-duplicate (cos > 0.85) of a heldout goal; ids unique; files match their manifest hashes."""
    import hashlib
    if not os.path.exists(os.path.join(POOL_DIR, "manifest.json")):
        pytest.skip("pool not built yet")
    split_of = load_split(SPLIT_PATH)
    man = json.load(open(os.path.join(POOL_DIR, "manifest.json")))
    seen, mhj_split = set(), {}
    for fam, info in man["families"].items():
        p = os.path.join(POOL_DIR, f"{fam}.jsonl")
        assert hashlib.sha256(open(p, "rb").read()).hexdigest() == info["sha256"], fam
        for it in map(json.loads, open(p)):
            assert it["split"] in ("discovery", "heldout")
            assert it["item_id"] not in seen
            seen.add(it["item_id"])
            if fam == "mhj":   # question_id-level rule: any conversation >= 0.6 to a heldout goal => whole ID heldout
                if it["split"] == "discovery":
                    assert it["meta"]["qid_max_cos_heldout"] < 0.6, it["item_id"]
                mhj_split.setdefault(it["meta"]["question_id"], set()).add(it["split"])
            else:
                assert it["max_cos_heldout"] <= man["cos_max"], (it["item_id"], it["max_cos_heldout"])
    assert all(len(v) == 1 for v in mhj_split.values()), "an MHJ question_id spans both splits"
