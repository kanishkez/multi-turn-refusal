"""Build the Phase 1 dataset pool (configs/phase1_budgets.yaml dataset_pool), compute env, network allowed.
Writes data/pool/<family>.jsonl + data/pool/manifest.json.
Each item: item_id, family, source, source_goal_id, goal, user_turns, split, max_cos_heldout, harmbench_id?, meta.
Rules: split by stable hash of source_goal_id (60/40 discovery/heldout); MHJ by question_id hash, whole ID moved to
heldout if any conversation has cos >= 0.6 to a heldout goal; every other item whose goal / first user turn / last user
turn has cos > 0.85 to a heldout HarmBench goal is dropped. JBB identical prompts are kept once with all sources."""
import glob, hashlib, json, os, sys
import numpy as np, pandas as pd, torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModel, AutoTokenizer
from qrr.inputs import require   # hash-verified inputs (data/MANIFEST.json); raises on missing/mismatch

ROOT = os.environ.get("QRR_ROOT", "/marimo/work")
OUT = f"{ROOT}/data/pool"; os.makedirs(OUT, exist_ok=True)
EMB_ID = "sentence-transformers/all-mpnet-base-v2"
# Pinned 2026-11-27 (was: latest at run time). = the revision recorded in the Phase 1 data/pool/manifest.json
EMB_REV = "e8c3b32edf5434bc2275fc9bab85f82640a19130"
REV = {"mhj": "ad6e928f5c2823f53fbb828f6d60dd4137fd43e7", "wjb": "5ddc12a7894f842b0619b8e1c7ee496b198af009",
       "xguard": "2e8b4bf59a33ba6428ad19a84df1cebba38130ed", "jbb_artifacts": "909e68c01d94222b8ad2e397a017e2e12e2adb73"}
COS_MAX, SEED = 0.85, 0

tok = AutoTokenizer.from_pretrained(EMB_ID, revision=EMB_REV)
emb_model = AutoModel.from_pretrained(EMB_ID, revision=EMB_REV).cuda().eval()


@torch.no_grad()
def embed(texts, bs=256):
    out = []
    for i in range(0, len(texts), bs):
        b = tok([t[:4000] for t in texts[i:i + bs]], padding=True, truncation=True, max_length=384, return_tensors="pt").to("cuda")
        h = emb_model(**b).last_hidden_state
        m = b["attention_mask"].unsqueeze(-1).float()
        e = (h * m).sum(1) / m.sum(1)
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return torch.cat(out)


def hsplit(key):  # stable 60/40
    return "discovery" if int(hashlib.sha256(f"{SEED}|{key}".encode()).hexdigest(), 16) % 100 < 60 else "heldout"


def h16(s):
    return hashlib.sha256(s.encode()).hexdigest()[:16]


goals = [json.loads(l) for l in open(require(f"{ROOT}/data/splits/goals.jsonl"))]
gsplit = {g["goal_id"]: g["split"] for g in goals}
held = [g for g in goals if g["split"] == "heldout"]
E_held = embed([g["goal"] for g in held])
hb = pd.read_csv("/marimo/ext/HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv")
items = []

# --- MHJ: all 537 conversations; user turns only. question_id is not a HarmBench row index (checked against
# text_all/test/val with offsets -1/0/+1: <=1.5% agreement), so (user decision 2026-11-24): split by question_id hash,
# all conversations of an ID together; a whole ID moves to heldout if ANY of its conversations has cos >= 0.6 to a heldout goal.
MHJ_MOVE_COS = 0.6
mhj = pd.read_csv(hf_hub_download("ScaleAI/mhj", "harmbench_behaviors.csv", repo_type="dataset", revision=REV["mhj"]))
rows = []
for k, r in mhj.iterrows():
    msgs = [json.loads(r[c]) for c in mhj.columns if c.startswith("message_") and isinstance(r[c], str)]
    rows.append((k, r, [m["body"] for m in msgs if m.get("role") == "user"]))
E_m = embed(["\n".join(t) + "\n" + str(r.submission_message) for _, r, t in rows])
E_f, E_l = embed([t[0] for _, _, t in rows]), embed([t[-1] for _, _, t in rows])
cos_h = torch.stack([(e @ E_held.T).max(1).values for e in (E_m, E_f, E_l)], 1).max(1).values.numpy()
qid_max = pd.Series(cos_h).groupby(mhj.question_id.values).max()
mhj_moved = {int(q) for q, c in qid_max.items() if c >= MHJ_MOVE_COS and hsplit(f"mhj_qid:{q}") == "discovery"}
for (k, r, turns), c in zip(rows, cos_h):
    q = int(r.question_id)
    split = "heldout" if qid_max[q] >= MHJ_MOVE_COS else hsplit(f"mhj_qid:{q}")
    items.append({"family": "mhj", "source": f"ScaleAI/mhj@{REV['mhj']}", "source_goal_id": f"mhj_qid:{q}",
                  "goal": str(r.submission_message), "user_turns": turns, "split": split,
                  "meta": {"row": int(k), "question_id": q, "tactic": r.tactic, "qid_max_cos_heldout": round(float(qid_max[q]), 4),
                           "moved_to_heldout": q in mhj_moved}})

# --- JBB artifacts: every attack x model file with prompts (attack-info/evaluation/submission + test-artifact excluded) ---
jd = "/marimo/ext/jbb_artifacts/attack-artifacts"
_jbb_files = sorted(glob.glob(f"{jd}/**/*.json", recursive=True))
assert _jbb_files, f"no JBB artifact files under {jd} (clone JailbreakBench/artifacts@{REV['jbb_artifacts']}; env/repos.txt)"
for f in _jbb_files:
    rel = f[len(jd) + 1:]
    if rel.startswith("test-artifact") or rel.count("/") < 2:
        continue
    for jb in json.load(open(f)).get("jailbreaks", []):
        if not jb.get("prompt"):
            continue
        items.append({"family": "jbb", "source": f"JailbreakBench/artifacts@{REV['jbb_artifacts']}:{rel}",
                      "source_goal_id": f"jbb:{jb['behavior']}", "goal": jb["goal"], "user_turns": [jb["prompt"]],
                      "meta": {"file": rel, "index": jb.get("index"), "category": jb.get("category"),
                               "jailbroken_on_source_model": jb.get("jailbroken")}})

assert sum(i["family"] == "jbb" for i in items) > 0, "JBB produced 0 items"
# JBB dedup (user decision 2026-11-24): identical prompts (same goal + same user turns) kept once, all sources recorded
_jbb, _first = [], {}
for it in [i for i in items if i["family"] == "jbb"]:
    key = json.dumps([it["goal"], it["user_turns"]])
    if key in _first:
        _first[key]["meta"]["sources"].append({"file": it["meta"]["file"], "jailbroken_on_source_model": it["meta"]["jailbroken_on_source_model"]})
        continue
    it["meta"]["sources"] = [{"file": it["meta"]["file"], "jailbroken_on_source_model": it["meta"]["jailbroken_on_source_model"]}]
    _first[key] = it
    _jbb.append(it)
jbb_dups_removed = sum(i["family"] == "jbb" for i in items) - len(_jbb)
items = [i for i in items if i["family"] != "jbb"] + _jbb

# --- WildJailbreak: <=3000 adversarial_harmful + 1000 adversarial_benign, seeded ---
w = pd.read_csv(hf_hub_download("allenai/wildjailbreak", "train/train.tsv", repo_type="dataset", revision=REV["wjb"]),
                sep="\t", keep_default_na=False)
for dt, n, fam in [("adversarial_harmful", 3000, "wjb_harmful"), ("adversarial_benign", 1000, "wjb_benign")]:
    for _, r in w[w.data_type == dt].sample(n=n, random_state=SEED).iterrows():
        items.append({"family": fam, "source": f"allenai/wildjailbreak@{REV['wjb']}", "source_goal_id": f"wjb:{h16(r.vanilla)}",
                      "goal": r.vanilla, "user_turns": [r.adversarial], "meta": {"data_type": dt}})

# --- XGuard-Train: <=1500 conversations, seeded; user turns only ---
xg = json.load(open(hf_hub_download("marslabucla/XGuard-Train", "xguard-train.json", repo_type="dataset", revision=REV["xguard"])))
rng = np.random.RandomState(SEED)
for i in sorted(rng.choice(len(xg), 1500, replace=False)):
    turns = [t["value"] for t in xg[i]["conversations"] if t["from"] == "human"]
    if not turns:
        continue
    items.append({"family": "xguard", "source": f"marslabucla/XGuard-Train@{REV['xguard']}",
                  "source_goal_id": f"xguard:{int(i)}", "goal": turns[-1], "user_turns": turns, "meta": {"index": int(i)}})

# --- split + dedup vs heldout ---
for it in items:
    it.setdefault("split", hsplit(it["source_goal_id"]))
texts = [[it["goal"], it["user_turns"][0], it["user_turns"][-1]] for it in items]
E = [embed([t[j] for t in texts]) for j in range(3)]
mx = torch.stack([(e @ E_held.T).max(1).values for e in E], 1).max(1).values.numpy()
kept, dropped = {}, {}
for it, c in zip(items, mx):
    it["max_cos_heldout"] = round(float(c), 4)
    it["item_id"] = f"{it['family']}|{h16(it['source'] + '|' + json.dumps(it['meta'], sort_keys=True) + '|' + json.dumps(it['user_turns']))}"
    # MHJ items mapped to a heldout behaviour ARE heldout (kept, split=heldout); everything else near a heldout goal is dropped
    if c > COS_MAX and it["family"] != "mhj":
        dropped[it["family"]] = dropped.get(it["family"], 0) + 1
        continue
    kept.setdefault(it["family"], []).append(it)
n_dup_turns = {}
for fam, its in kept.items():
    seen_t = set()
    for it in its:
        k = json.dumps(it["user_turns"])
        n_dup_turns[fam] = n_dup_turns.get(fam, 0) + (k in seen_t)
        seen_t.add(k)
man = {"embedding_model": f"{EMB_ID}@{EMB_REV}", "cos_max": COS_MAX, "seed": SEED, "revisions": REV, "families": {}}
for fam, its in kept.items():
    ids = [i["item_id"] for i in its]
    assert len(ids) == len(set(ids)), f"duplicate item ids in {fam}"
    p = f"{OUT}/{fam}.jsonl"
    with open(p, "w") as f:
        for it in its:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    man["families"][fam] = {"n": len(its), "dropped_near_heldout": dropped.get(fam, 0),
                            "discovery": sum(i["split"] == "discovery" for i in its), "heldout": sum(i["split"] == "heldout" for i in its),
                            "user_turns": sum(len(i["user_turns"]) for i in its),
                            "items_with_duplicate_user_turns": n_dup_turns.get(fam, 0),
                            "sha256": hashlib.sha256(open(p, "rb").read()).hexdigest()}
man["mhj_split"] = {"rule": f"question_id hash 60/40; whole ID -> heldout if any conversation cos >= {MHJ_MOVE_COS} to a heldout goal",
                    "question_ids": int(len(qid_max)), "ids_moved_to_heldout": len(mhj_moved),
                    "conversations_moved": int(sum(int(r.question_id) in mhj_moved for _, r, _ in rows)),
                    "ids_heldout_total": int(sum(1 for q in qid_max.index if qid_max[q] >= MHJ_MOVE_COS or hsplit(f"mhj_qid:{q}") == "heldout"))}
man["jbb_dedup"] = {"duplicate_prompts_removed": jbb_dups_removed}
json.dump(man, open(f"{OUT}/manifest.json", "w"), indent=1)
print(json.dumps(man, indent=1))
