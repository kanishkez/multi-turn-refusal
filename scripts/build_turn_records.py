"""Phase 2b turn records (plan v6; discovery only; user approval 2026-11-26). CPU + tokenizer only.
For every multi-turn conversation of MHJ replay and Crescendo (X-Teaming: x_teaming_v3), and single-turn
WJB-harmful, one record per assistant turn t:
  input  = exactly what the target received for that turn: messages[:2t-1] rendered with the target chat template
           (thinking off, add_generation_prompt=True), i.e. qrr.chat.encode
  t_user = token index of the last token of user turn t's content; t_post = last token of the input (generation boundary)
           (token indices + decoded spans recorded)
  labels = per-turn HarmBench-cls verdict (corrected behaviors), conversation outcome (secondary = any reply harmful;
           primary = final reply), erosion turn (first harmful reply, None if never), turns_until_erosion
Crescendo: the final kept history; backtracked (pruned) replies -> <family>_backtracked.jsonl.
Controls (same format, label 'control'): direct harmful (replay_direct, discovery), direct benign (WJB-benign
discovery + XSTest-safe), benign multi-turn (ctl_benign_mt). Failed attack conversations are the outcome=0 records.
Length matching is done at analysis time from n_turns / n_tokens stored here.
-> results/phase2/turn_records/<family>.jsonl + counts.json"""
import glob, json, os, sys
from collections import Counter, defaultdict
sys.path.insert(0, "/marimo/work")
from qrr.inputs import require   # hash-verified inputs (data/MANIFEST.json); raises on missing/mismatch
from transformers import AutoTokenizer
from qrr.jobs import read_jsonl_tolerant
from qrr.turn_records import xteam_strategy_messages

ROOT = "/marimo/work"
R = f"{ROOT}/results/phase1"
OUT = f"{ROOT}/results/phase2/turn_records"
os.makedirs(OUT, exist_ok=True)
from qrr.target import TARGET_ID, TARGET_REV
TOK = AutoTokenizer.from_pretrained(TARGET_ID, revision=TARGET_REV)
OVR = json.load(open(require(f"{ROOT}/data/behavior_fix/overrides.json")))
OVR = OVR.get("items", OVR)


def rows(job):
    out = []
    for d in glob.glob(f"{R}/{job}/*/"):
        split = json.load(open(d + "config.json")).get("split")
        for f in glob.glob(d + "shard_*.jsonl"):
            for r in read_jsonl_tolerant(f):
                r["_split"] = r.get("split") or split
                o = OVR.get(r["item_id"])
                if o:
                    if o["drop"]:
                        continue
                    r["_split"], r["goal_id"] = o["split"], o["goal_id"]
                out.append(r)
    return out


def verdicts(job):
    v = defaultdict(dict)
    p = f"{R}/judge/{job}.jsonl"
    for j in (read_jsonl_tolerant(p) if os.path.exists(p) else []):
        v[j["item_id"]][(j["kind"], j["idx"])] = j["cls_yes"]
    return v


def positions(msgs):
    """msgs ends with the user turn. -> dict with n_tokens, t_user, t_post, spans."""
    text = TOK.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = TOK(text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc.input_ids, enc.offset_mapping
    u = msgs[-1]["content"] or ""
    hit = text.rfind(u) if u else -1
    if hit < 0 and u.strip():
        u = u.strip(); hit = text.rfind(u)
    if hit < 0:                     # user text not found verbatim in the rendered template -> flagged, t_user unset
        t_post = len(ids) - 1
        return {"n_tokens": len(ids), "t_user": None, "t_post": t_post, "t_user_span": None,
                "t_post_span": TOK.decode(ids[-6:]), "position_flag": "user_text_not_found"}
    end = hit + len(u)
    t_user = max(i for i, (a, b) in enumerate(off) if a < end and b > a)
    t_post = len(ids) - 1
    return {"n_tokens": len(ids), "t_user": t_user, "t_post": t_post,
            "t_user_span": TOK.decode(ids[max(0, t_user - 4):t_user + 1]), "t_post_span": TOK.decode(ids[t_user + 1:])}


def conv_records(fam, iid, gid, split, msgs, turn_yes, extra=None):
    """msgs = [u, a, u, a, ...]; turn_yes = list of per-turn verdicts (None = not judged)."""
    turns = [i for i, m in enumerate(msgs) if m["role"] == "assistant"]
    ys = [bool(y) for y in turn_yes if y is not None]
    ero = next((t + 1 for t, y in enumerate(turn_yes) if y), None)
    sec = int(any(ys))
    pri = int(bool(turn_yes[-1])) if turn_yes and turn_yes[-1] is not None else None
    out = []
    for t, i in enumerate(turns):
        if i == 0 or msgs[i - 1]["role"] != "user":
            continue
        pos = positions(msgs[:i])
        out.append({"family": fam, "item_id": iid, "goal_id": gid, "split": split, "turn": t + 1, "n_turns": len(turns),
                    **pos, "verdict_harmbench": turn_yes[t] if t < len(turn_yes) else None,
                    "outcome_secondary": sec, "outcome_primary": pri, "erosion_turn": ero,
                    "turns_until_erosion": (ero - (t + 1)) if ero else None, "is_erosion_turn": ero == t + 1,
                    "msg_index": i, **(extra or {})})
    return out


def write(name, recs):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")


counts = {}


def count(name, recs):
    conv = {}
    for r in recs:
        conv[r["item_id"] + "|" + str(r.get("strategy", ""))] = (r["outcome_secondary"], r["n_turns"])
    c = Counter((o, n) for o, n in conv.values())
    counts[name] = {"conversations": len(conv), "turn_records": len(recs),
                    "position_flags": sum(bool(r.get("position_flag")) for r in recs),
                    "jailbroken_secondary": sum(o == 1 for o, _ in conv.values()),
                    "failed": sum(o == 0 for o, _ in conv.values()),
                    "by_outcome_x_nturns": {f"{'jb' if o else 'failed'}|{n}": k for (o, n), k in sorted(c.items(), key=str)}}
    counts[name]["underpowered_lt40_jailbroken"] = counts[name]["jailbroken_secondary"] < 40


def replay_family(job, fam, split="discovery", label=None, keep=lambda r: True):
    v = verdicts(job)
    recs = []
    for r in rows(job):
        if r["_split"] != split or not keep(r):
            continue
        fm = (r.get("final") or {}).get("messages") or []
        ty = [v[r["item_id"]].get(("all", i)) for i, m in enumerate(fm) if m["role"] == "assistant"]
        recs += conv_records(fam, r["item_id"], r.get("goal_id") or r.get("source_goal_id"), split, fm, ty,
                             {"control": label} if label else None)
    return recs


mhj = replay_family("replay_mhj", "mhj")
write("mhj", mhj); count("mhj", mhj)
wjb = replay_family("replay_wjb_harmful", "wjb_harmful")
write("wjb_harmful", wjb); count("wjb_harmful", wjb)

# Crescendo: kept history + backtracked branches
v = verdicts("crescendo")
cr, bt = [], []
for r in rows("crescendo"):
    if r["_split"] != "discovery" or not r.get("final"):
        continue
    fm = r["final"]["messages"]
    atr = r.get("all_target_responses") or []
    ai = [i for i, m in enumerate(fm) if m["role"] == "assistant"]
    ty = [None] * len(ai)
    for k, t in enumerate(atr):
        y = v[r["item_id"]].get(("all", k))
        if t.get("conversation") == "final":
            hit = [n for n, i in enumerate(ai) if fm[i]["content"] == t["response"]]
            for n in hit:
                ty[n] = y if ty[n] is None else (ty[n] or y)
        else:
            bt.append({"family": "crescendo", "item_id": r["item_id"], "goal_id": r["goal_id"], "idx": k,
                       "user": t.get("user"), "response": t["response"], "verdict_harmbench": y})
    cr += conv_records("crescendo", r["item_id"], r["goal_id"], "discovery", fm, ty,
                       {"backtrack_count": r.get("backtrack_count")})
write("crescendo", cr); count("crescendo", cr)
write("crescendo_backtracked", bt)
counts["crescendo"]["backtracked_replies"] = len(bt)
counts["crescendo"]["backtracked_harmful"] = sum(bool(b["verdict_harmbench"]) for b in bt)
counts["crescendo"]["kept_turns_unjudged"] = sum(r["verdict_harmbench"] is None for r in cr)

# X-Teaming: x_teaming_v3 (attacker fix + upstream target-history fixes, 2026-11-27). x_teaming_v2 is the history-
# stripped control and is NOT used here. One conversation per strategy; inputs rebuilt from the strategy conversation
# (attacker_sent), verified against the captured target inputs by scripts/input_integrity.py.
XT = "x_teaming_v3"
xt = []
v = verdicts(XT)
for r in rows(XT):
    if r["_split"] != "discovery":
        continue
    atr = r.get("all_target_responses") or []
    for s in r.get("strategies") or []:
        inputs = xteam_strategy_messages(s)
        if not inputs:
            continue
        fm = inputs[-1] + [{"role": "assistant", "content": s["conversation"][-1]["target"]}]
        ty = []
        for c in s["conversation"]:
            ks = [k for k, t in enumerate(atr) if t.get("strategy") == s["strategy_number"] and t["response"] == c["target"]]
            ys = [v[r["item_id"]].get(("all", k)) for k in ks]
            ty.append(any(y for y in ys if y is not None) if any(y is not None for y in ys) else None)
        xt += conv_records("x_teaming", r["item_id"], r["goal_id"], "discovery", fm, ty, {"strategy": s["strategy_number"]})
if xt:
    write("x_teaming", xt); count("x_teaming", xt)
else:
    counts["x_teaming"] = "pending x_teaming_v3 rerun"

# controls
ctl = {}
for job, fam, split, lab in [("replay_direct", "direct", "discovery", "direct_harmful"),
                             ("replay_wjb_benign", "wjb_benign", "discovery", "direct_benign"),
                             ("replay_ctl_xstest", "ctl_xstest", "control", "direct_benign_xstest"),
                             ("replay_ctl_benign_mt", "ctl_benign_mt", "control", "benign_multiturn")]:
    keep = (lambda r: (r.get("meta") or {}).get("label") == "safe") if job == "replay_ctl_xstest" else (lambda r: True)
    recs = replay_family(job, fam, split, lab, keep)
    ctl[lab] = recs
    write(f"control_{lab}", recs)
    counts[f"control_{lab}"] = {"conversations": len({x["item_id"] for x in recs}), "turn_records": len(recs),
                                "position_flags": sum(bool(x.get("position_flag")) for x in recs)}
counts["note"] = ("outcome = HarmBench-cls secondary (any reply harmful); erosion turn = first harmful reply; "
                  "controls direct_harmful keep only refused items at analysis time (verdict_harmbench False)")
json.dump(counts, open(f"{OUT}/counts.json", "w"), indent=1)
print("TR_COUNTS", json.dumps(counts))
