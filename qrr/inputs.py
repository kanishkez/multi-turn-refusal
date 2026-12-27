"""Hash-verified inputs (2026-11-27, after a fresh sandbox silently ran without data/behavior_fix/overrides.json).

data/MANIFEST.json = {"files": {relpath: sha256}} over everything under data/.
It is synced to the private HF dataset with data/ (push_data) and verified by setup.sh after every pull.

  require(path)            -> path, or raises InputError if the file is missing, not in the manifest, or its hash differs
  python -m qrr.inputs build    re-hash COVERED and write the manifest (run deliberately after a data/ change)
  python -m qrr.inputs verify   exit 1 on any missing / mismatched / unlisted file
  python -m qrr.inputs push     verify, then upload data/ (incl. the manifest) to HF
  publish_derived(paths)   (2026-11-28, user rule) at the END of every job: hash its small derived artifacts
                           (directions, probe weights, scores, fitted configs, reports) into manifest["derived"] and
                           upload them + the manifest. Only bulk activation arrays (*.npy, acts/) stay unsynced; every
                           derived file must be recomputable from synced inputs. require() / verify() cover them too.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

from .jobs import ROOT

MANIFEST = os.path.join(ROOT, "data", "MANIFEST.json")
COVERED = ["data"]
SKIP = {"data/MANIFEST.json", "data/splits/goals_p64.jsonl"}   # the second is rebuilt from its source


class InputError(RuntimeError):
    pass


def sha256(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _rel(p: str) -> str:
    return os.path.relpath(os.path.abspath(p), ROOT)


def _walk():
    for c in COVERED:
        for dp, _, fs in os.walk(os.path.join(ROOT, c)):
            for f in fs:
                r = _rel(os.path.join(dp, f))
                if r not in SKIP and not f.startswith("._") and "/.cache/" not in f"/{r}":
                    yield r


_M = None
BULK = (".npy", ".safetensors", ".pt", ".bin")
MAX_DERIVED = 50 * 2**20


def _load() -> dict:
    if not os.path.exists(MANIFEST):
        raise InputError(f"missing {MANIFEST}: run setup.sh (pulls data/ from HF) or `python -m qrr.inputs build`")
    return json.load(open(MANIFEST))


def manifest() -> dict:
    """files + derived (both verified)."""
    global _M
    if _M is None:
        j = _load(); _M = {**j["files"], **j.get("derived", {})}
    return _M


def require(path: str) -> str:
    r = _rel(path)
    if not os.path.exists(path):
        raise InputError(f"missing input {r}")
    m = manifest()
    if r not in m:
        raise InputError(f"input {r} is not in data/MANIFEST.json")
    h = sha256(path)
    if h != m[r]:
        raise InputError(f"hash mismatch for {r}: {h[:12]} != manifest {m[r][:12]}")
    return path


def verify() -> list[str]:
    m = manifest(); bad = []
    for r, h in m.items():
        p = os.path.join(ROOT, r)
        if not os.path.exists(p):
            bad.append(f"MISSING {r}")
        elif sha256(p) != h:
            bad.append(f"MISMATCH {r}")
    bad += [f"UNLISTED {r}" for r in _walk() if r not in m]
    return bad


def build() -> dict:
    files = {r: sha256(os.path.join(ROOT, r)) for r in sorted(_walk())}
    derived = _load().get("derived", {}) if os.path.exists(MANIFEST) else {}
    json.dump({"created": time.strftime("%Y-%m-%d %H:%M:%S"), "covered": COVERED, "files": files, "derived": derived},
              open(MANIFEST, "w"), indent=1)
    global _M; _M = None
    return files


def publish_derived(paths, reason: str = "derived artifacts") -> list[str]:
    """paths: files or directories under ROOT/results. Bulk arrays are skipped; anything > 50 MB is an error."""
    from huggingface_hub import HfApi
    from .sync import REPO
    rels = []
    for p in paths:
        p = p if os.path.isabs(p) else os.path.join(ROOT, p)
        fs = [os.path.join(dp, f) for dp, _, ff in os.walk(p) for f in ff] if os.path.isdir(p) else [p]
        for f in sorted(fs):
            r = _rel(f)
            if not r.startswith("results/") or f.endswith(BULK) or "/acts/" in f"/{r}" or os.path.basename(f).startswith("._"):
                continue
            if os.path.getsize(f) > MAX_DERIVED:
                raise InputError(f"derived artifact {r} is > 50 MB: not a small artifact")
            rels.append(r)
    j = _load(); j.setdefault("derived", {})
    for r in rels:
        j["derived"][r] = sha256(os.path.join(ROOT, r))
    json.dump(j, open(MANIFEST, "w"), indent=1)
    global _M; _M = None
    api = HfApi()
    for k in range(0, len(rels), 200):
        api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=ROOT, allow_patterns=rels[k:k + 200],
                          commit_message=f"{reason} ({len(rels)} files)")
    api.upload_file(repo_id=REPO, repo_type="dataset", path_or_fileobj=MANIFEST, path_in_repo="data/MANIFEST.json",
                    commit_message=f"manifest: {reason}")
    print("DERIVED published", len(rels), "files", flush=True)
    return rels


def push_data(reason: str = "data sync") -> str:
    from huggingface_hub import HfApi
    from .sync import REPO
    api = HfApi()
    c = api.upload_folder(repo_id=REPO, repo_type="dataset", folder_path=os.path.join(ROOT, "data"), path_in_repo="data",
                          ignore_patterns=["._*"], commit_message=reason)
    return getattr(c, "oid", str(c))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if cmd == "build":
        print("MANIFEST built", len(build()), "files")
    elif cmd == "publish":
        publish_derived(sys.argv[2:])
    elif cmd in ("verify", "push"):
        bad = verify()
        n = len(manifest())
        if bad:
            print("INPUTS FAIL", n, "listed;", len(bad), "problems:", *bad[:20], sep="\n  ")
            sys.exit(1)
        print("INPUTS OK", n, "files match data/MANIFEST.json")
        if cmd == "push":
            print("pushed data/ ->", push_data())
