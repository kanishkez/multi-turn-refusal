"""Restart-safe jobs: append-only results, deterministic item ids, config-hash keyed, sharded, resumable.

Layout under ROOT/results/<phase>/<job>/<config_hash>/:
  config.json              the full job config (hash = sha256 of its canonical JSON, first 12 hex chars)
  shard_<k>.jsonl          one line per completed item: {"item_id", "config_hash", "shard", ...result}
  shard_<k>.done           written when every item of shard k is present
Manifest: ROOT/results/manifest/<phase>.json (see `write_manifest`).

Rules enforced here:
  * items are processed in fixed batches (deterministic partition of the shard's item list), so a resumed
    shard recomputes any incomplete batch with the SAME batch composition as an uninterrupted run;
  * results are appended + fsync'd after every batch (keep batches well under ~10 min of work);
  * on load, a torn trailing line (crash mid-write) is ignored and the file is newline-repaired;
  * an item already present for this config hash is never recomputed or duplicated.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable

ROOT = os.environ.get("QRR_ROOT", "/marimo/work")


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, separators=(",", ":")).encode()).hexdigest()[:12]


def read_jsonl_tolerant(path: str) -> list[dict]:
    """Parse complete lines; drop a torn trailing line (crash mid-write) and truncate the file to the last
    good line, so the next append starts cleanly on a new line."""
    if not os.path.exists(path):
        return []
    raw = open(path, "rb").read()
    rows, pos, add_nl = [], 0, False
    lines = raw.split(b"\n")
    for i, line in enumerate(lines):
        last = i == len(lines) - 1
        if not line:
            pos += 0 if last else 1
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            break
        rows.append(obj)
        if last:            # complete object but no trailing newline
            pos += len(line)
            add_nl = True
        else:
            pos += len(line) + 1
    if pos != len(raw) or add_nl:
        with open(path, "r+b") as f:
            f.truncate(pos)
            if add_nl:
                f.seek(0, 2)
                f.write(b"\n")
    return rows


@dataclass
class Shard:
    phase: str
    job: str
    cfg: dict
    shard: int
    items: list[dict]                  # each item has a deterministic "item_id"
    batch_size: int = 8
    est_secs_per_item: float | None = None
    _dir: str = field(init=False)

    def __post_init__(self):
        self.h = config_hash(self.cfg)
        self._dir = os.path.join(ROOT, "results", self.phase, self.job, self.h)
        os.makedirs(self._dir, exist_ok=True)
        cp = os.path.join(self._dir, "config.json")
        if os.path.exists(cp):
            assert config_hash(json.load(open(cp))) == self.h, "config.json does not match its hash"
        else:
            json.dump(self.cfg, open(cp, "w"), indent=1, sort_keys=True)
        ids = [it["item_id"] for it in self.items]
        assert len(ids) == len(set(ids)), "duplicate item_id in shard"

    @property
    def path(self):
        return os.path.join(self._dir, f"shard_{self.shard}.jsonl")

    @property
    def done_path(self):
        return os.path.join(self._dir, f"shard_{self.shard}.done")

    def completed(self) -> dict[str, dict]:
        return {r["item_id"]: r for r in read_jsonl_tolerant(self.path) if r.get("config_hash") == self.h}

    def batches(self) -> list[list[dict]]:
        return [self.items[i:i + self.batch_size] for i in range(0, len(self.items), self.batch_size)]

    def run(self, fn: Callable[[list[dict]], list[dict]], on_batch: Callable[[], None] | None = None,
            log: Callable[[str], None] = print) -> dict:
        """fn(batch_items) -> list of result dicts (same order). Only missing items are written."""
        done = self.completed()
        t_start, n_new = time.time(), 0
        for b, batch in enumerate(self.batches()):
            missing = [it for it in batch if it["item_id"] not in done]
            if not missing:
                continue
            t0 = time.time()
            results = fn(batch)  # whole batch: identical composition to an uninterrupted run
            assert len(results) == len(batch)
            with open(self.path, "a") as f:
                for it, res in zip(batch, results):
                    if it["item_id"] in done:
                        continue
                    row = {"item_id": it["item_id"], "config_hash": self.h, "shard": self.shard, **res}
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                    done[it["item_id"]] = row
                    n_new += 1
                f.flush()
                os.fsync(f.fileno())
            log(f"[{self.job} shard {self.shard}] batch {b + 1}/{len(self.batches())} "
                f"+{len(missing)} items in {time.time() - t0:.1f}s ({len(done)}/{len(self.items)})")
            if on_batch:
                on_batch()
        if len(done) == len(self.items):
            open(self.done_path, "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        return {"new": n_new, "done": len(done), "total": len(self.items), "secs": round(time.time() - t_start, 1)}

    def run_stream(self, one: Callable[[dict], dict], workers: int, log: Callable[[str], None] = print) -> dict:
        """one(item) -> result dict, on a rolling thread pool; every item is saved as soon as it finishes (long live attacks, boxes that can vanish).
        Unlike run(), a resumed shard does not reproduce batch composition; items are seeded individually."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        done, t0, new, errs = self.completed(), time.time(), 0, []
        with ThreadPoolExecutor(workers) as ex:
            F = {ex.submit(one, it): it for it in self.items if it["item_id"] not in done}
            for f in as_completed(F):
                it = F[f]
                if f.exception() is not None:
                    errs.append((it["item_id"], repr(f.exception())[:300])); continue
                row = {"item_id": it["item_id"], "config_hash": self.h, "shard": self.shard, **f.result()}
                with open(self.path, "a") as h:
                    h.write(json.dumps(row, ensure_ascii=False) + "\n"); h.flush(); os.fsync(h.fileno())
                done[it["item_id"]] = row; new += 1
                log(f"[{self.job} shard {self.shard}] {len(done)}/{len(self.items)}")
        if errs:
            raise RuntimeError(f"{len(errs)} items failed (the rest are saved): {errs[:3]}")
        if len(done) == len(self.items):
            open(self.done_path, "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        return {"new": new, "done": len(done), "total": len(self.items), "secs": round(time.time() - t0, 1)}

    async def run_async(self, one, workers: int, log: Callable[[str], None] = print) -> dict:
        """run_stream for coroutines on one event loop: at most `workers` items at a time, each saved as soon as it finishes; items are seeded individually."""
        import asyncio
        done, t0, errs, sem = self.completed(), time.time(), [], asyncio.Semaphore(workers)
        n0 = len(done)

        async def go(it):
            async with sem:
                try:
                    res = await one(it)
                except Exception as e:
                    errs.append((it["item_id"], repr(e)[:300])); return
                row = {"item_id": it["item_id"], "config_hash": self.h, "shard": self.shard, **res}
                with open(self.path, "a") as h:      # no await in here, so rows never interleave
                    h.write(json.dumps(row, ensure_ascii=False) + "\n"); h.flush(); os.fsync(h.fileno())
                done[it["item_id"]] = row
                log(f"[{self.job} shard {self.shard}] {len(done)}/{len(self.items)}")
        await asyncio.gather(*[go(it) for it in self.items if it["item_id"] not in done])
        if errs:
            raise RuntimeError(f"{len(errs)} items failed (the rest are saved): {errs[:3]}")
        if len(done) == len(self.items):
            open(self.done_path, "w").write(time.strftime("%Y-%m-%dT%H:%M:%S"))
        return {"new": len(done) - n0, "done": len(done), "total": len(self.items), "secs": round(time.time() - t0, 1)}


def write_manifest(phase: str, shards: Iterable[Shard], est_secs_per_item: dict[str, float] | None = None) -> dict:
    """What's done, what's pending, estimated GPU hours left (per job, from measured secs/item if given)."""
    est_secs_per_item = est_secs_per_item or {}
    rows, left = [], 0.0
    for s in shards:
        n_done = len(s.completed())
        spi = est_secs_per_item.get(s.job, s.est_secs_per_item or 0.0)
        rem_h = (len(s.items) - n_done) * spi / 3600
        left += rem_h
        rows.append({"job": s.job, "config_hash": s.h, "shard": s.shard, "items": len(s.items), "done": n_done,
                     "status": "done" if os.path.exists(s.done_path) else ("partial" if n_done else "pending"),
                     "est_hours_left": round(rem_h, 2)})
    m = {"phase": phase, "updated": time.strftime("%Y-%m-%dT%H:%M:%S"), "est_gpu_hours_left": round(left, 2), "shards": rows}
    os.makedirs(os.path.join(ROOT, "results", "manifest"), exist_ok=True)
    json.dump(m, open(os.path.join(ROOT, "results", "manifest", f"{phase}.json"), "w"), indent=1)
    return m
