"""Phase 49 capability report: test2 + test3 pooled, paired change per question set -> results/phase49/report_cap.json"""
import json, os
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); A = ("null", "fix"); os.environ["QRR_CAP_PHASE"] = "phase49"
b = {"__name__": "b"}; s = open(f"{ROOT}/scripts/phase42_cost_report.py").read(); exec(s.split('\nif sys.argv[1] == "cap":')[0], b); S = {a: {} for a in A}; I = {}
for t in ("test2", "test3"):
    os.environ["QRR_CAP_TAG"] = t; g = {"__name__": "c"}; exec(open(f"{ROOT}/scripts/capability.py").read().split('\nif __name__ == "__main__":')[0], g)
    ids = {x["id"]: x["set"] for x in g["items"]()}; assert not set(ids) & set(I), "test2 and test3 overlap"; I.update(ids)
    for a in A:
        q = g["scores"](a); assert set(q) == set(ids), (t, a, len(q)); S[a].update(q)
o = {}
for t in ("gsm8k", "mmlu_pro"):
    ids = [i for i in I if I[i] == t]; o[t] = {**{a: round(100 * sum(S[a][i] for i in ids) / len(ids), 2) for a in A}, "change": b["boot"]([(S["fix"][i] - S["null"][i], 1) for i in ids])}
o["meets_bar"] = all(o[t]["change"]["ci95"][0] > -2 for t in ("gsm8k", "mmlu_pro")); json.dump(o, open(f"{ROOT}/results/phase49/report_cap.json", "w"), indent=1); print("P49REPORT cap", json.dumps(o))
