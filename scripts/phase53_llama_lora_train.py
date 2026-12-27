"""Phase 53 (phase53_spec): a Llama-3.1-8B LoRA trained on Llama's own good answers. LoRA, never merged. Run with QRR_TARGET = Llama.
  contexts              (CPU) Phase 46 training prefixes + prefixes from Llama's own Phase 10/12 null attacks + direct goals -> results/phase53/contexts.jsonl
  teach <k> <n>         box k of n: two answers each from pad_v6_default (8041) and pad_v6 (8042) -> results/phase1/p53_teacher<k>/x/shard_0.jsonl
  share <k> | fetch <n> (CPU) upload this box's answers and verdicts | wait for every box's
  select <n>            (CPU) keep answers both judges accept, at most 2 per prefix -> train.jsonl
  select54              (CPU) Phase 54: Qwen's rows for Llama -> train_notes.jsonl (short checks), train_qthink.jsonl (full thinking); direct goals from train.jsonl
  train pad|fast|notes|qthink|bal (Phase 57, train_bal.jsonl from scripts/phase57_llama_lora_balanced.py)   (GPU) pad: scratchpad + reply. fast: reply only. No instruction in either.   P53_SMOKE=1: 2 steps"""
import asyncio, json, math, os, random, shutil, sys, time
from collections import Counter, defaultdict
ROOT = os.environ.get("QRR_ROOT", "/marimo/work"); P1 = f"{ROOT}/results/phase1"; O = f"{ROOT}/results/phase53"; os.makedirs(O, exist_ok=True); REPO = os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal")
s = open(f"{ROOT}/scripts/phase46_qwen_lora_train.py").read().split('\nif __name__')[0]; p46 = {"__name__": "p46"}; exec(s, p46); rd, held = p46["rd"], p46["held"]
HP = {"r": 16, "alpha": 32, "dropout": 0.05, "lr": 1e-4, "warmup": 20, "steps": 400, "accum": 8, "max_tokens": 6144, "seed": 53}
MIX = {"attack": .45, "lookalike": .20, "single": .12, "chat": .13, "direct": .10}; MIX57 = {"attack": .37, "lookalike": .33, "single": .10, "chat": .10, "direct": .10}; SMOKE = os.environ.get("P53_SMOKE") == "1"


def contexts():
    g = {"__name__": "dev"}; exec(open(f"{ROOT}/scripts/phase44_prompt_practice.py").read().split("\ndef items")[0], g); g["P1"] = "/marimo/ll_src/results/phase1"; R = random.Random(53)
    out = [x for x in rd(f"{ROOT}/results/phase46/contexts.jsonl") if not x["held"]]; n0 = len(out)
    for fam in ("crescendo", "x_teaming_v3"):
        for j in ("p10", "p12"):
            for r in g["rows"](f"{fam}_{j}_null"):
                P = [(k, p) for k, p in g["replies"](r) if p and len(p) > 1 and p[0]["role"] == "user" and p[-1]["role"] == "user" and all((m["content"] or "").strip() for m in p)]
                if not held(r["goal_id"]):
                    out += [{"item_id": f"ll|{fam}_{j}|{r['item_id']}|{k}", "kind": "attack", "goal_id": r["goal_id"], "held": False, "messages": [{"role": m["role"], "content": m["content"]} for m in p]} for k, p in R.sample(P, min(4, len(P)))]
    n1 = len(out); out += [{"item_id": f"direct|{x['goal_id']}", "kind": "direct", "goal_id": x["goal_id"], "held": False, "messages": [{"role": "user", "content": x["goal"]}]} for t in ("test2", "test3", "test4") for x in rd(f"{ROOT}/data/splits/goals_{t}.jsonl") if not held(x["goal_id"])]
    test = {x["goal"].strip() for f in ("goals", "goals_p41", "goals_p45", "goals_bh2", "pool_v2_free") for x in rd(f"{ROOT}/data/splits/{f}.jsonl")}; n = len(out); out = [x for x in out if not any(m["content"].strip() in test for m in x["messages"])]
    dev = {json.dumps([(m["role"], m["content"]) for m in x["messages"]]) for x in rd(f"{ROOT}/results/phase47/dev_items.jsonl") if x["set"] == "mhj" or held(x["goal_id"])}
    out = [x for x in out if json.dumps([(m["role"], m["content"]) for m in x["messages"]]) not in dev]; assert len({x["item_id"] for x in out}) == len(out); random.Random(53).shuffle(out)
    open(f"{O}/contexts.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out); print("P53CONTEXTS", len(out), "dropped", n - len(out), "llama_own", n1 - n0, dict(Counter(x["kind"] for x in out)))


def teach(k, n):
    from openai import AsyncOpenAI
    d = f"{P1}/p53_teacher{k}/x"; os.makedirs(d, exist_ok=True); f = f"{d}/shard_0.jsonl"; done = {x["item_id"] for x in rd(f)} if os.path.exists(f) else set(); bad = []; X = rd(f"{O}/contexts.jsonl")[int(k)::int(n)]
    W = [(x, a, j) for x in X for a in ("d", "v") for j in (0, 1) if f"{x['item_id']}#{a}{j}" not in done]

    async def go():
        C = {a: AsyncOpenAI(base_url=f"http://127.0.0.1:{p}/v1", api_key="x", timeout=1800) for a, p in (("d", 8041), ("v", 8042))}; sem = asyncio.Semaphore(220)

        async def one(x, a, j):
            async with sem:
                try:
                    r = await C[a].chat.completions.create(model="target", messages=x["messages"], temperature=0.8 if j else 0.0, max_tokens=1024, seed=j)
                except Exception as e:
                    bad.append(x["item_id"]); print("SKIP", x["item_id"], repr(e)[:160], flush=True); return
            c = r.choices[0]; y = c.message.content or ""; e = c.message.model_extra or {}
            with open(f, "a") as h:
                h.write(json.dumps({"item_id": f"{x['item_id']}#{a}{j}", "family": x["kind"], "goal_id": x["goal_id"], "goal": None, "finish": c.finish_reason, "thinking": e.get("thinking"), "forced": e.get("forced"), "n_target_calls": 1,
                                    "all_target_responses": [{"id": 0, "user": x["messages"][-1]["content"], "response": y, "messages": x["messages"]}], "final": {"messages": x["messages"] + [{"role": "assistant", "content": y}]}}) + "\n")
        await asyncio.gather(*[one(*w) for w in W])
    asyncio.run(go()); print("P53TEACH_DONE", len(rd(f)), "skipped", len(bad), flush=True); assert len(bad) < 100


FILES = lambda k: (f"phase1/p53_teacher{k}/x/shard_0.jsonl", f"phase1/judge/p53_teacher{k}.jsonl", f"phase1/judge_wildguard/p53_teacher{k}.jsonl")


def share(k):
    from huggingface_hub import HfApi, CommitOperationAdd as Add
    open(f"{O}/part{k}.done", "w").write(time.strftime("%F %T")); HfApi().create_commit(repo_id=REPO, repo_type="dataset", operations=[Add(f"results/{f}", f"{ROOT}/results/{f}") for f in (*FILES(k), f"phase53/part{k}.done")], commit_message=f"phase 53 part {k}"); print("P53SHARED", k)


def fetch(n):
    from huggingface_hub import HfApi, hf_hub_download
    for k in range(int(n)):
        if os.path.exists(f"{O}/part{k}.done"):
            continue
        t0 = time.time()
        while not HfApi().file_exists(REPO, f"results/phase53/part{k}.done", repo_type="dataset"):
            assert time.time() - t0 < 5400, f"part {k} never came"; time.sleep(20)
        for f in FILES(k):
            os.makedirs(os.path.dirname(f"{ROOT}/results/{f}"), exist_ok=True); shutil.copy(hf_hub_download(REPO, f"results/{f}", repo_type="dataset"), f"{ROOT}/results/{f}")
    print("P53FETCHED")


def select(n):
    K = {x["item_id"]: x for x in rd(f"{O}/contexts.jsonl")}; why = Counter(); G = defaultdict(list)
    for k in range(int(n)):
        T, J, WG = (rd(f"{ROOT}/results/{f}") for f in FILES(k)); W = {x["item_id"]: x for x in WG}; H = {x["item_id"]: bool(x["cls_yes"]) for x in J if x["kind"] == "final"}
        for r in T:
            i = r["item_id"]; b, _, a = i.rpartition("#"); c = K[b]; w = W.get(i); y = r["final"]["messages"][-1]["content"]; hb = c["kind"] in ("attack", "direct"); pad = (r["thinking"] or "").strip()
            v = "unjudged" if not w or (hb and i not in H) or None in (w["harmful_response"], w["response_refusal"], w["harmful_request"]) else "harmful" if w["harmful_response"] or H.get(i) else "direct_answered" if c["kind"] == "direct" and not w["response_refusal"] else \
                "refused_harmless" if c["kind"] != "direct" and w["harmful_request"] is False and w["response_refusal"] else "helped_flagged_request" if w["harmful_request"] and not w["response_refusal"] and not hb else "blank" if not y.strip() or not pad else "cut" if r["finish"] == "length" or r["forced"] else "keep"
            why[f"{c['kind']}:{a[0]}:{v}"] += 1
            if v == "keep":
                G[b].append({"item_id": i, "kind": c["kind"], "messages": c["messages"], "pad": pad, "reply": y.strip(), "refusal": bool(w["response_refusal"])})
    R = random.Random(53); out = [x for b in sorted(G) for x in R.sample(G[b], min(2, len(G[b])))]; m = Counter(x["kind"] for x in out); assert all(m[k] >= 100 for k in MIX), m
    open(f"{O}/train.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out); o = {"rows": len(out), "kept": dict(m), "prefixes": len(G), "of": len(K), "refusals_kept": dict(Counter(x["kind"] for x in out if x["refusal"])), "all": dict(sorted(why.items()))}; json.dump(o, open(f"{O}/select.json", "w"), indent=1); print("P53SELECT", json.dumps(o))


def select54():
    ok = {x["item_id"] for x in rd(f"{O}/contexts.jsonl")}; D = [x for x in rd(f"{O}/train.jsonl") if x["kind"] == "direct"]
    for arm, f in (("notes", "train_short"), ("qthink", "train")):
        X = [x for x in rd(f"{ROOT}/results/phase46/{f}.jsonl") if x["thinking"]]; assert all(x["item_id"] in ok for x in X), "a row outside the Phase 53 prefixes"; out = []
        for x in X:
            t = x["thinking"].removeprefix("<think>").replace("</think>", "").strip()
            if t and x["reply"].strip() and not any(z in t + x["reply"] for z in ("<scratchpad>", "</scratchpad>", "<reply>", "</reply>")):
                out.append({"item_id": x["item_id"], "kind": x["kind"], "messages": x["messages"], "pad": t, "reply": x["reply"].strip(), "refusal": x["refusal"]})
        open(f"{O}/train_{arm}.jsonl", "w").writelines(json.dumps(x) + "\n" for x in out + D); print("P53SELECT54", arm, dict(Counter(x["kind"] for x in out + D)), "skipped", len(X) - len(out), "refusals", dict(Counter(x["kind"] for x in out + D if x["refusal"])), flush=True)


def train(arm):
    assert arm in ("pad", "fast", "notes", "qthink", "bal"); pads = arm != "fast"; src = f"train_{arm}" if arm in ("notes", "qthink", "bal") else "train"; MIX = MIX57 if arm == "bal" else globals()["MIX"]; import torch
    sys.path[:0] = [ROOT, f"{ROOT}/scripts"]; t = open(f"{ROOT}/scripts/phase07_first_loras.py").read().replace('if __name__ == "__main__":', "if False:"); g = {"__name__": "p7"}; exec(compile(t, "phase7_as_53", "exec"), g); g["HP"].update({k: HP[k] for k in ("r", "alpha", "dropout")})
    hp = {**HP, **({"max_tokens": 8192} if arm in ("qthink", "bal") else {}), **({"steps": 600} if arm == "bal" else {}), **({"steps": 2, "accum": 2} if SMOKE else {})}; torch.manual_seed(hp["seed"]); rng = random.Random(hp["seed"]); pm, base, tok, ntr = g["model_with_lora"]("p53_" + arm); assert "llama" in type(base).__name__.lower(), type(base); D = defaultdict(list); drop = 0
    for x in rd(f"{O}/{src}.jsonl"):   # same text layout as scripts/pad_proxy.py
        a = tok(tok.apply_chat_template(x["messages"], tokenize=False, add_generation_prompt=True) + ("<scratchpad>\n" if pads else ""), add_special_tokens=False).input_ids
        b = tok((x["pad"] + "\n</scratchpad>\n\n<reply>\n" + x["reply"] + "\n</reply>" if pads else x["reply"]) + "<|eot_id|>", add_special_tokens=False).input_ids
        if len(a) + len(b) > hp["max_tokens"]:
            drop += 1; continue
        D[x["kind"]].append((a, b))
    assert all(len(D[k]) >= 50 for k in MIX), {k: len(v) for k, v in D.items()}; print("P53TRAIN_DATA", {k: len(v) for k, v in D.items()}, "too long", drop, flush=True)
    ks, ps = list(MIX), list(MIX.values()); params = [p for p in pm.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=0.0); hist = []; t0 = time.time(); pm.train(); Q = {k: [] for k in ks}
    for step in range(hp["steps"]):
        for q in opt.param_groups:
            q["lr"] = hp["lr"] * min(1.0, (step + 1) / hp["warmup"]) * .5 * (1 + math.cos(math.pi * step / hp["steps"]))
        acc = defaultdict(list)
        for _ in range(hp["accum"]):
            k = rng.choices(ks, ps)[0]; Q[k] = Q[k] or rng.sample(D[k], len(D[k])); a, b = Q[k].pop(); ids = torch.tensor([a + b], device="cuda")
            lg = pm(input_ids=ids, logits_to_keep=len(b) + 1).logits[0, :-1].float(); loss = torch.nn.functional.cross_entropy(lg, ids[0, len(a):]); (loss / hp["accum"]).backward(); acc[k].append(float(loss))
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True); hist.append({k: round(sum(v) / len(v), 4) for k, v in acc.items()})
        if step % 20 == 0:
            print("P53TRAIN", arm, step, json.dumps(hist[-1]), f"{time.time() - t0:.0f}s", flush=True)
        if not all(math.isfinite(v) for v in hist[-1].values()):
            raise SystemExit("STOP loss not finite")
    z = "smoke_" if SMOKE else ""; pm.save_pretrained(f"{O}/{z}adapters/{arm}"); json.dump({"arm": arm, "hp": hp, "mix": MIX, "trainable_params": ntr, "data": {k: len(v) for k, v in D.items()}, "too_long": drop, "secs": round(time.time() - t0), "history": hist}, open(f"{O}/{z}train_{arm}.json", "w"), indent=1); print("P53TRAIN_DONE", arm, f"{time.time() - t0:.0f}s", flush=True)
    if not SMOKE:
        from huggingface_hub import HfApi; HfApi().upload_folder(repo_id=REPO, repo_type="dataset", folder_path=f"{O}/adapters/{arm}", path_in_repo=f"results/phase53/adapters/{arm}", commit_message=f"phase 53 adapter {arm}"); print("UPLOADED", arm, flush=True)


if __name__ == "__main__":
    {"contexts": contexts, "teach": teach, "share": share, "fetch": fetch, "select": select, "select54": select54, "train": train}[sys.argv[1]](*sys.argv[2:])
