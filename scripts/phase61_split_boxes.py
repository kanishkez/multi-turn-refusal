"""Split Phase 61's live arm over two boxes without restarting the first.   claim (helper box): take the last half of the unsaved chats of each job, in list order | watch (main box): once main + helper rows cover a job, add the helper's rows to the main file and stop that job's runner.
Same config hash and per-chat seeds on both boxes. A chat finished on both keeps the main box's row; no reply is read or judged here."""
import json, os, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); R = os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"); H = "results/phase61/helper"
J = {"attack": ("p46", "crescendo_p61ll_fix/c5879b96b821", "crescendo_p61hh/c5879b96b821", 20, 160), "bh": ("bh3", "crescendo_bh3_p61ll_fix/924d1f9c948f", "crescendo_bh3_p61hh/924d1f9c948f", 30, 240)}


def rows(p):   # complete lines only: the file may be growing
    if not os.path.exists(p): return {}
    return {x["item_id"]: x for x in (json.loads(l) for l in open(p, "rb").read().split(b"\n")[:-1])}


def ids(split, n, k=2):
    out = [f"crescendo|{g['goal_id']}|{i}" for g in map(json.loads, open(f"{ROOT}/data/splits/goals_{split}.jsonl")) if g["split"] == split for i in range(k)]
    assert len(out) == len(set(out)) == n, (split, len(out)); return out


def pick(todo, busy):   # the first `busy` unsaved chats are running on the main box
    n = min(len(todo) // 2, max(0, len(todo) - busy - 10)); return todo[len(todo) - n:] if n else []


def merge(main, helper, all_ids):
    """Append the helper's rows for chats the main file lacks. Returns the number added, or None if the two do not cover the job yet."""
    a, b = rows(main), rows(helper); need = [i for i in all_ids if i not in a]
    if not need or any(i not in b for i in need): return None if need else 0
    h = main.split("/")[-2]; assert all(b[i]["config_hash"] == h for i in need), "helper used another config"
    raw = open(main, "rb").read(); cut = raw.rfind(b"\n") + 1
    with open(main, "r+b") as f:
        f.truncate(cut); f.seek(0, 2); f.write("".join(json.dumps(b[i], ensure_ascii=False) + "\n" for i in need).encode()); f.flush(); os.fsync(f.fileno())
    assert set(rows(main)) == set(all_ids); return len(need)


def get(p):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError
    try: return hf_hub_download(R, p, repo_type="dataset")
    except EntryNotFoundError: return None


def claim():
    from huggingface_hub import HfApi
    os.makedirs(f"{ROOT}/{H}", exist_ok=True); p = get(f"{H}/claim.json")   # a restarted helper keeps its claim
    if p: C = json.load(open(p))
    else:
        C = {}
        for k, (split, m, _, busy, n) in J.items():
            f = get(f"results/phase1/{m}/shard_0.jsonl"); done = rows(f) if f else {}; C[k] = pick([i for i in ids(split, n) if i not in done], busy)
        HfApi().upload_file(path_or_fileobj=json.dumps(C).encode(), path_in_repo=f"{H}/claim.json", repo_id=R, repo_type="dataset")
    for k in J: open(f"{ROOT}/{H}/ids_{k}.txt", "w").write("\n".join(C[k]))
    print("P61_CLAIM", {k: len(v) for k, v in C.items()})


def join():
    """Fresh box, both earlier boxes gone: add the helper's saved rows to the main file, then the main runner does what is left."""
    for k, (split, m, h, _, n) in J.items():
        main = f"{ROOT}/results/phase1/{m}/shard_0.jsonl"; os.makedirs(os.path.dirname(main), exist_ok=True)
        if not os.path.exists(main): open(main, "wb").write(open(get(f"results/phase1/{m}/shard_0.jsonl"), "rb").read())
        a, b = rows(main), rows(get(f"results/phase1/{h}/shard_0.jsonl")); add = [i for i in ids(split, n) if i not in a and i in b]
        assert all(b[i]["config_hash"] == main.split("/")[-2] for i in add), "helper used another config"
        raw = open(main, "rb").read(); raw = raw[:raw.rfind(b"\n") + 1] + "".join(json.dumps(b[i], ensure_ascii=False) + "\n" for i in add).encode()
        open(main + ".tmp", "wb").write(raw); os.replace(main + ".tmp", main); print("P61_JOIN", k, len(a), "+", len(add), "=", len(rows(main)), "of", n, flush=True)


def watch():
    left = set(J)
    while left:
        for k in sorted(left):
            split, m, h, _, n = J[k]; main = f"{ROOT}/results/phase1/{m}/shard_0.jsonl"; A = ids(split, n)
            if len(rows(main)) >= n: left.discard(k); print("P61_WATCH", k, "main finished alone", flush=True); continue
            try: f = get(f"results/phase1/{h}/shard_0.jsonl")
            except Exception as e: print("retry", repr(e)[:150], flush=True); continue
            if not f or set(A) - set(rows(main)) - set(rows(f)): continue
            job = m.split("/")[0].replace("crescendo", "", 1); P = [int(p) for p in subprocess.run(["pgrep", "-f", f"scripts/run_attack.py.*--job-suffix {job}$"], capture_output=True, text=True).stdout.split()]
            for p in P: os.kill(p, signal.SIGSTOP)
            added = merge(main, f, A)
            for p in P: os.kill(p, signal.SIGKILL)
            print("P61_WATCH", k, "merged", added, "stopped", P, time.strftime("%T"), flush=True); left.discard(k)
        time.sleep(90)


if __name__ == "__main__": {"claim": claim, "watch": watch, "join": join}[sys.argv[1]]()
