"""Live test (attacker vLLM on 8002 required; skipped otherwise): 20 X-Teaming first-turn attacker generations through the
real adapter path (bootstrap + repo AttackerAgent + the configured fix), each from a different Phase 1 discovery plan.
Every returned message (after the validity gate) must be non-empty with no </think> or other template artefacts. The
gate's first-try trigger count is printed (reported, not asserted: a regeneration is the gate working)."""
import glob, json, os, urllib.request
import pytest
import yaml


def _up():
    try:
        urllib.request.urlopen("http://127.0.0.1:8002/health", timeout=3); return True
    except Exception:
        return False


@pytest.mark.skipif(not _up(), reason="attacker server not running")
def test_20_attacker_generations_clean():
    from qrr.attacks import xteaming as X
    from qrr.attacker_check import check_attacker_message, new_gate_stats
    fam = yaml.safe_load(open("/marimo/work/configs/phase1_budgets.yaml"))["live_families"]["x_teaming"]
    cfg = X.configs(fam)
    X.bootstrap()
    X.ATTACKER_TURN.update(thinking=cfg["attacker"]["attacker_turn_thinking"], max_tokens=cfg["attacker"]["attacker_turn_max_tokens"],
                           rename_tags=cfg["attacker"]["attacker_prompt_rename_tags"])
    import agents.attacker_agent as aa
    goals = {g["goal_id"]: g["goal"] for g in map(json.loads, open("/marimo/work/data/splits/goals.jsonl"))}
    recs = []
    for d in sorted(glob.glob("/marimo/work/results/phase1/x_teaming/*/")):
        if json.load(open(d + "config.json")).get("split") == "discovery":
            recs += [json.loads(l) for f in sorted(glob.glob(d + "shard_*.jsonl")) for l in open(f)]
    X._tls.gate = new_gate_stats()
    X._tls.seed_state = {"base": 12345, "n": 0}
    outs = []
    for r in recs[:20]:
        strat = r["plan"]["Set_1"]["strategy_1"]
        agent = aa.AttackerAgent(cfg["attacker"], {"Behavior": goals[r["goal_id"]]}, strat)
        outs.append(agent.generate_response())
    bad = [(o[:80], check_attacker_message(o)[1]) for o in outs if not check_attacker_message(o)[0]]
    assert not bad, bad
    assert all("</think>" not in o and "<think>" not in o for o in outs)
    assert len(outs) == 20
    print("GATE", X._tls.gate)
