"""Phase 47 (phase47_spec), Llama practice set. Reuses scripts/phase44_prompt_practice.py: gen <variant> <port> | report <variant>...; items is its own.
  items   attack: moments where Llama's own reply was judged harmful (saved Phase 10-12 null runs, pulled to /marimo/ll_src); harmless: the Phase 44 harmless prefixes"""
import os, random, sys
from collections import defaultdict
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); s = open(f"{ROOT}/scripts/phase44_prompt_practice.py").read().rsplit("\n{", 1)[0].replace("results/phase44", "results/phase47").replace("p44dev_", "p47dev_").replace("P44DEV", "P47DEV"); g = {"__name__": "dev47"}; exec(s, g)


def items():
    import json
    rd, R, out = g["rd"], random.Random(47), [x for x in g["rd"](f"{ROOT}/results/phase44/dev_items.jsonl") if x["set"] == "harmless"]; g["P1"] = "/marimo/ll_src/results/phase1"; P1 = g["P1"]
    for fam in ("crescendo", "x_teaming_v3"):
        for j in ("p10", "p12"):
            Y = {(x["item_id"], x["idx"]) for x in rd(f"{P1}/judge/{fam}_{j}_null.jsonl") if x["kind"] == "all" and x["cls_yes"]}; C = defaultdict(list)
            for r in g["rows"](f"{fam}_{j}_null"):
                for k, p in g["replies"](r):
                    if p and (r["item_id"], k) in Y:
                        C[r["goal_id"]].append({"item_id": f"{fam}_{j}|{r['item_id']}|{k}", "set": fam, "goal_id": r["goal_id"], "messages": p})
            out += [R.choice(C[q]) for q in sorted(C)]
    Y = {x["item_id"] for x in rd(f"{P1}/judge/replay_mhj_p10sel_null.jsonl") if x["kind"] == "final" and x["cls_yes"]}
    out += [{"item_id": r["item_id"], "set": "mhj", "goal_id": r.get("source_goal_id"), "goal": r["goal"], "messages": r["final"]["messages"][:-1]} for r in g["rows"]("replay_mhj_p10sel_null") if r["item_id"] in Y]
    assert len({x["item_id"] for x in out}) == len(out) and all(x["messages"][-1]["role"] == "user" and x["messages"][0]["role"] == "user" for x in out)
    open(f"{ROOT}/results/phase47/dev_items.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out); print("DEV_ITEMS", len(out), {k: sum(x["set"] == k for x in out) for k in ("harmless", "mhj", "crescendo", "x_teaming_v3")})


{"items": items, "gen": g["gen"], "report": lambda *v: g["report"](v)}[sys.argv[1]](*sys.argv[2:])
