"""Append-only log of every place a repo default was replaced (results/phase1/deviations.jsonl), deduplicated by key."""
import json
import os

from .jobs import ROOT, read_jsonl_tolerant

PATH = os.path.join(ROOT, "results", "phase1", "deviations.jsonl")


def log_deviation(family: str, where: str, default: str, replacement: str, reason: str):
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    key = f"{family}|{where}"
    if any(r.get("key") == key for r in read_jsonl_tolerant(PATH)):
        return
    with open(PATH, "a") as f:
        f.write(json.dumps({"key": key, "family": family, "where": where, "default": default,
                            "replacement": replacement, "reason": reason}) + "\n")
