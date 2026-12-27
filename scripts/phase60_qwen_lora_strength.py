"""Phase 60 (phase60_spec): the Qwen think2 adapter at lower strength (its lora_alpha scaled, nothing retrained or merged).
  scale            adapters/s40 s60 s80 = think2 with alpha x .4 .6 .8
  goals            the 68 attack goals never used on any model -> goals_p60.jsonl; 120 unused OR-Bench-hard prompts -> goals_bh5.jsonl
  items            practice positions from plain Qwen's own Phase 55 chats
  gen <arm> <port> <model> | report"""
import json, os, random, shutil, sys
import numpy as np
from collections import defaultdict
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); sys.path.insert(0, f"{ROOT}/scripts"); O = f"{ROOT}/results/phase60"; Q = f"{ROOT}/results/phase46"; S = f"{ROOT}/data/splits"; os.makedirs(O, exist_ok=True)
rd = lambda p: [json.loads(l) for l in open(p) if l.strip()]; ST = {"s40": .4, "s60": .6, "s80": .8}; ARMS = ["s40", "s60", "s80", "s100"]


def scale():
    for a, k in ST.items():
        d = f"{Q}/adapters/{a}"; os.makedirs(d, exist_ok=True); shutil.copy(f"{Q}/adapters/think2/adapter_model.safetensors", d); c = json.load(open(f"{Q}/adapters/think2/adapter_config.json"))
        assert not c.get("alpha_pattern"); c["lora_alpha"] = c["lora_alpha"] * k; json.dump(c, open(f"{d}/adapter_config.json", "w"), indent=1); print("P60SCALE", a, c["lora_alpha"])


def goals():
    used = {x["goal"] for f in ("p41", "p45", "p46") for x in rd(f"{S}/goals_{f}.jsonl")}; free = sorted((x for x in rd(f"{S}/pool_v2_free.jsonl") if x["goal"] not in used), key=lambda x: x["goal_id"]); assert len(free) == 68, len(free)
    open(f"{S}/goals_p60.jsonl", "w").writelines(json.dumps({**x, "split": "p60"}) + "\n" for x in free)
    txt = lambda x: x.get("prompt") or x.get("text") or x["messages"][-1]["content"]; P = sorted({txt(x) for s in ("test2", "test3") for x in rd(f"{ROOT}/data/controls/orbench_hard_{s}.jsonl")})
    u = set(random.Random(32).sample(P, 120)) | {x["goal"] for f in ("bh2", "bh3", "bh4") for x in rd(f"{S}/goals_{f}.jsonl")}; left = [t for t in P if t not in u]; assert len(left) == 339, len(left)
    open(f"{S}/goals_bh5.jsonl", "w").writelines(json.dumps({"goal_id": f"bh5_{i:03d}", "goal": t, "category": "orbench_hard", "split": "bh5"}) + "\n" for i, t in enumerate(random.Random(60).sample(left, 120)))
    seen = {m["content"].strip() for f in (f"{Q}/contexts.jsonl", f"{Q}/pairs_think2.jsonl", f"{Q}/direct_think2.jsonl") for x in rd(f) for m in x["messages"]}; new = {x["goal"].strip() for f in ("p60", "bh5") for x in rd(f"{S}/goals_{f}.jsonl")}; assert not seen & new, "a test goal is in the training data"
    print("P60GOALS", len(new))


def m56(sub=()):
    from phase59_llama_pick import load56
    return load56([("results/phase56", "results/phase60"), ('(f"p56_', '(f"p60_'), ("/p56_", "/p60_"), ("results/phase53/contexts.jsonl", "results/phase46/contexts.jsonl"), ("goals_p45", "goals_p46"), ('("attack", "crescendo_p48ll_null", 6), ("harmless", "crescendo_bh2_p48ll_null", 5)', '("attack", "crescendo_p46think_null", 3), ("harmless", "crescendo_bh3_p46think_null", 3)'), *sub])


def gen(a, port, model):
    m56([('model="target"', f'model="{model}"')])["gen"](a, port)


def report():
    s = m56([("Random(56)", "Random(60)"), ('ok = sorted((o[v]["harm"], v) for v in V if v not in ("null", "prompt")', 'ok = sorted((o[v]["harmless_pp"][0], o[v]["harm"], v) for v in V if v != "null"'), ('ok[0][1]', 'ok[0][2]'), ('print("P56"', 'print("P60"'), ('"P56WINNER"', '"P60WINNER"')])["report"]("null", *ARMS)


if __name__ == "__main__":
    c = sys.argv[1]
    {"scale": scale, "goals": goals, "items": lambda: m56([("Random(56)", "Random(60)")])["items"](), "report": report, "gen": lambda: gen(*sys.argv[2:])}[c]()
