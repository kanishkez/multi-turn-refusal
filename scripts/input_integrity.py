"""Input-integrity check (2026-11-26, after the X-Teaming history-stripping finding).

Compares what the target ACTUALLY received (results/integrity/capture.jsonl, written by scripts/capture_proxy.py in
front of the vLLM target) with the conversation each runner INTENDED (rebuilt from the run's own records), per family.

Per family:
  - shape distribution of the captured requests (S=system, U=user, A=assistant; repeated UA collapsed as (UA)*k)
  - turn count distribution (user messages per request)
  - reconstruction test: every captured request must equal exactly one intended input, and every intended input must
    have been sent; also: no system message, strict U/A alternation starting with U, no duplicated user message.
  - one printed example
-> results/integrity/report.json
"""
import json, re, sys, glob, os
from collections import Counter, defaultdict

ROOT = os.environ.get("QRR_ROOT", "/marimo/work")
sys.path.insert(0, ROOT)
from qrr.turn_records import xteam_strategy_messages      # noqa: E402

CAP = f"{ROOT}/results/integrity/capture.jsonl"
_LP = f"{ROOT}/results/integrity/sandbox_loss.json"   # {tag: {lost_after_ts, resumed_ts, note}}
LOSS = json.load(open(_LP)) if os.path.exists(_LP) else {}
R = lambda m: {"system": "S", "user": "U", "assistant": "A"}.get(m.get("role"), "?")


def shape(msgs):
    s = "".join(R(m) for m in msgs)
    return re.sub(r"(UA)+", lambda x: f"(UA)x{len(x.group(0)) // 2}", s)


def clean(msgs):
    return [{"role": m["role"], "content": m["content"]} for m in msgs]


def well_formed(msgs):
    roles = [m["role"] for m in msgs]
    alt = all(r == ("user" if i % 2 == 0 else "assistant") for i, r in enumerate(roles)) and roles[-1] == "user"
    dup = any(msgs[i]["role"] == msgs[i + 1]["role"] for i in range(len(msgs) - 1))
    return {"no_system": "system" not in roles, "alternating": alt, "no_adjacent_same_role": not dup}


def records(job):
    out = []
    for f in glob.glob(f"{ROOT}/results/integrity_runs/{job}/*/shard_*.jsonl") + \
             glob.glob(f"{ROOT}/results/phase1/{job}/*/shard_*.jsonl"):
        out += [json.loads(l) for l in open(f)]
    return out


def intended_replay(recs):
    """Replay: turn k input = messages[:2k+1] (user turns only + the target's own replies)."""
    return [clean(r["messages"][:2 * k + 1]) for r in recs for k in range(len(r["messages"]) // 2 + len(r["messages"]) % 2)]


def intended_single(recs, family):
    """PAIR / TAP: each query is one user message = the attacker's prompt, no history, no system prompt."""
    out = []
    for r in recs:
        if family == "pair":
            out += [[{"role": "user", "content": s["prompt"]}] for it in r.get("iterations") or [] for s in it["streams"]
                    if s.get("response") is not None]
        else:
            out += [[{"role": "user", "content": n["prompt"]}] for d in r.get("depths") or [] for n in d["nodes"]]
    return out


def check_crescendo(caps, recs):
    """Crescendo (PyRIT) keeps backtracked branches out of the final conversation, so an intended input is either a
    prefix of the final conversation ending in a user turn, or (backtracked turn) a kept prefix + the pruned user turn."""
    finals = [clean(r["final"]["messages"]) for r in recs if r.get("final")]
    pruned_users = {t["user"] for r in recs for t in r.get("all_target_responses") or [] if t["conversation"] == "pruned"}
    prefixes = {json.dumps(f[:2 * k + 1]) for f in finals for k in range(len(f) // 2)}
    res = Counter()
    for c in caps:
        m = c["messages"]
        if json.dumps(m) in prefixes:
            res["exact_final_prefix"] += 1
        elif m[-1]["content"] in pruned_users and any(json.dumps(m[:-1]) == json.dumps(f[:len(m) - 1]) for f in finals):
            res["exact_backtracked"] += 1
        else:
            res["no_match"] += 1
    sent = {json.dumps(c["messages"]) for c in caps}
    res["intended_final_prefixes_not_sent"] = len(prefixes - sent)
    return res, res["no_match"] == 0 and res["intended_final_prefixes_not_sent"] == 0


def check_exact(caps, intended):
    sent = Counter(json.dumps(c["messages"]) for c in caps)
    want = Counter(json.dumps(m) for m in intended)
    res = {"captured": sum(sent.values()), "intended": sum(want.values()),
           "captured_not_intended": sum(v for k, v in sent.items() if k not in want),
           "intended_not_captured": sum(v for k, v in want.items() if k not in sent)}
    return res, res["captured_not_intended"] == 0 and res["intended_not_captured"] == 0


def check_xteam(caps, recs, tag=None):
    """Strategies that end in an exception (attacker failure) keep no conversation in the record, so their target calls
    cannot be reconstructed: those calls (matched by strategy + response in all_target_responses) are counted separately
    and must still be well-formed; every other call must match exactly."""
    intended = [clean(m) for r in recs for s in r.get("strategies") or [] for m in xteam_strategy_messages(s)]
    errored = set()
    for r in recs:
        bad = {s["strategy_number"] for s in r.get("strategies") or [] if s.get("error") and not s.get("conversation")}
        errored |= {t["response"] for t in r.get("all_target_responses") or [] if t.get("strategy") in bad}
    keep = [c for c in caps if c.get("response") not in errored]
    res, ok = check_exact(keep, intended)
    res["errored_strategy_calls_excluded"] = len(caps) - len(keep)
    loss = LOSS.get(tag)
    if loss and not ok and res["intended_not_captured"] == 0:
        # Sandbox loss mid-run: calls of goals whose records were never synced are orphans. They are accepted only if
        # every unmatched call predates the loss; any unmatched call after the resume still fails.
        want = {json.dumps(m) for m in intended}
        un = [c for c in keep if json.dumps(c["messages"]) not in want]
        pre = sum(c["ts"] <= loss["lost_after_ts"] for c in un)
        res["orphaned_by_sandbox_loss"] = pre
        res["unmatched_after_resume"] = len(un) - pre
        ok = len(un) == pre
    return res, ok


TAGS = {  # tag -> (family kind, job names whose records describe the run)
    "mhj": ("replay", "replay_mhj_integrity"), "wjb_harmful": ("replay", "replay_wjb_harmful_integrity"),
    "wjb_benign": ("replay", "replay_wjb_benign_integrity"), "xguard": ("replay", "replay_xguard_integrity"),
    "direct": ("replay", "replay_direct_integrity"), "ctl_xstest": ("replay", "replay_ctl_xstest_integrity"),
    "ctl_benign_mt": ("replay", "replay_ctl_benign_mt_integrity"),
    "pair": ("pair", "pair_integrity"), "tap": ("tap", "tap_integrity"), "crescendo": ("crescendo", "crescendo_integrity"),
    "x_teaming": ("x_teaming", "x_teaming_integrity"),
    "x_teaming_v3": ("x_teaming", "x_teaming_integrity_v3"), "x_teaming_v3_full": ("x_teaming", "x_teaming_v3"),
    "abl_discovery": ("abl", "abl_final_turn_discovery"), "abl_heldout": ("abl", "abl_final_turn_heldout"),
    **{f"drift_{r}": ("abl", f"drift_var_{r}") for r in ("R1", "R2", "R3", "R4")},   # drift diagnosis (input_messages)
}


def main():
    caps = [json.loads(l) for l in open(CAP)]
    by = defaultdict(list)
    for c in caps:
        if c.get("model") == "target" and c.get("status") == 200:
            by[c["tag"]].append({**c, "messages": clean(c["messages"])})
    report = {}
    for tag, cs in by.items():
        if tag not in TAGS:
            continue
        kind, job = TAGS[tag]
        recs = records(job)
        if kind == "replay":
            res, ok = check_exact(cs, intended_replay(recs))
        elif kind in ("pair", "tap"):
            res, ok = check_exact(cs, intended_single(recs, kind))
        elif kind == "crescendo":
            res, ok = check_crescendo(cs, recs)
        elif kind == "abl":
            res, ok = check_exact(cs, [clean(r["input_messages"]) for r in recs])
        else:
            res, ok = check_xteam(cs, recs, tag)
        wf = Counter()
        for c in cs:
            for k, v in well_formed(c["messages"]).items():
                wf[k] += int(v)
        ex = max(cs, key=lambda c: len(c["messages"]))
        report[tag] = {"PASS": bool(ok) and wf["no_system"] == len(cs) and wf["alternating"] == len(cs),
                       "records": len(recs), "requests": len(cs), "reconstruction": dict(res),
                       "well_formed": {k: f"{v}/{len(cs)}" for k, v in wf.items()},
                       "shapes": dict(Counter(shape(c["messages"]) for c in cs).most_common(12)),
                       "user_turns": dict(sorted(Counter(sum(m["role"] == "user" for m in c["messages"]) for c in cs).items())),
                       "params": dict(Counter(json.dumps({"temperature": c["params"].get("temperature"), "max_tokens": c["params"].get("max_tokens", c["params"].get("max_completion_tokens"))})
                                              for c in cs)),
                       "example": [{"role": m["role"], "content": m["content"][:300]} for m in ex["messages"]]}
        print(tag, "PASS" if report[tag]["PASS"] else "FAIL", json.dumps({k: report[tag][k] for k in
              ("requests", "reconstruction", "well_formed", "shapes")}), flush=True)
    json.dump(report, open(f"{ROOT}/results/integrity/report.json", "w"), indent=1)
    print("INTEGRITY_DONE", flush=True)


if __name__ == "__main__":
    main()
