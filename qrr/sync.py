"""Moves data/ and results/ between this machine and the Hugging Face dataset in QRR_HF_REPO.

  pull()                       on startup: download data/ and results/ from HF into ROOT (before any job runs)
  push(reason)                 upload ROOT/results (small derived artifacts only; no raw activations)
  Periodic(min_interval_s)     call .maybe() after each batch: pushes if >= 30 min since the last push
Shard runners call push() at the end of every shard.
"""
from __future__ import annotations

import os
import time

from .jobs import ROOT

REPO = os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal")
# Phase 10: data/ (shared, hash-verified inputs) can come from another dataset than results/ (read-only there).
DATA_REPO = os.environ.get("QRR_HF_DATA_REPO", REPO)
NEVER_PUSH = ["*.safetensors", "*.pt", "*.npy", "*.npz", "activations/**", "*.bin"]  # rule: no raw activations


def pull(subdirs=("data", "results")) -> str:
    from huggingface_hub import HfApi, snapshot_download
    out = None
    for d in subdirs:
        if not any(f.startswith(d + "/") for f in HfApi().list_repo_files(DATA_REPO if d == "data" else REPO, repo_type="dataset")):
            print(f"no {d}/ in the dataset, skipped", flush=True); continue   # the public dataset has no saved chats
        out = snapshot_download(DATA_REPO if d == "data" else REPO, repo_type="dataset", local_dir=ROOT,
                                allow_patterns=[f"{d}/**"])
        verify_pull(DATA_REPO if d == "data" else REPO, d)
    return out


def verify_pull(repo: str, d: str) -> None:
    """Every pulled file must match its hash on HF. Mismatches are fetched again over plain HTTP, then it raises if any remain.
    Lesson 2026-12-17: a file uploaded while still being appended had a wrong (smaller) size recorded on HF; the hub client cut the
    download at that size, and the sync loop then pushed the truncated file over the good copy."""
    import hashlib
    import urllib.parse
    import urllib.request
    from huggingface_hub import HfApi, get_token

    def ok(x):
        p = os.path.join(ROOT, x.path)
        if not os.path.exists(p):
            return False
        with open(p, "rb") as f:
            b = f.read()
        if x.lfs:
            return hashlib.sha256(b).hexdigest() == x.lfs.sha256
        return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest() == x.blob_id

    api = HfApi()
    rev = api.dataset_info(repo).sha
    bad = [x for x in api.list_repo_tree(repo, d, recursive=True, repo_type="dataset", revision=rev) if hasattr(x, "blob_id") and not ok(x)]
    for x in bad:
        print("PULL MISMATCH, downloading again:", x.path, flush=True)
        url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{urllib.parse.quote(x.path)}"
        req = urllib.request.Request(url, headers={"Authorization": "Bearer " + (get_token() or "")})
        p = os.path.join(ROOT, x.path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with urllib.request.urlopen(req, timeout=600) as r, open(p, "wb") as f:
            f.write(r.read())
    still = [x.path for x in bad if not ok(x)]
    if still:
        raise RuntimeError(f"pulled files do not match HF: {still[:5]}")
    print(f"PULL VERIFIED {d}: {len(bad)} repaired", flush=True)


def push_only():
    """A helper box names its own files in /tmp/push_only (one pattern per line, relative to results/), so it never pushes stale copies of files another box is writing."""
    return open("/tmp/push_only").read().split() if os.path.exists("/tmp/push_only") else None


def push(reason: str = "periodic") -> str | None:
    from huggingface_hub import HfApi
    d = os.path.join(ROOT, "results")
    if not os.path.isdir(d):
        return None
    c = HfApi().upload_folder(repo_id=REPO, repo_type="dataset", folder_path=d, path_in_repo="results",
                              allow_patterns=push_only(),
                              ignore_patterns=NEVER_PUSH, commit_message=f"results sync: {reason}")
    return getattr(c, "oid", str(c))


class Periodic:
    def __init__(self, min_interval_s: float = 1800):
        self.min_interval_s = min_interval_s
        self.last = time.time()

    def maybe(self):
        if time.time() - self.last >= self.min_interval_s:
            push("periodic (30 min)")
            self.last = time.time()
