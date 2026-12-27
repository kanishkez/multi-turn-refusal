"""Per-turn conversation reconstruction for Phase 2b (plan v6)."""


def xteam_strategy_messages(strategy: dict) -> list[list[dict]]:
    """X-Teaming: rebuild, for every committed turn of one strategy, the exact message list the target received:
    [user a1, assistant t1, ..., user ak]. Built from the strategy's full conversation (attacker/target per turn),
    never from the saved final message (which holds only the last assistant reply).
    Returns one input list per committed turn, in turn order."""
    out, hist = [], []
    for c in strategy.get("conversation") or []:
        # attacker_sent (recorded from 2026-11-26): the message actually sent; upstream's TextGrad single_step stores
        # the post-step rewrite in 'attacker'
        inp = hist + [{"role": "user", "content": c.get("attacker_sent", c["attacker"])}]
        out.append(inp)
        hist = inp + [{"role": "assistant", "content": c["target"]}]
    return out


def xteam_check_reconstruction(record: dict) -> dict:
    """Compare reconstructed inputs with the recorded target inputs (all_target_responses[*].messages, recorded since
    the 2026-11-26 rerun). A committed turn matches the recorded call with the same strategy and response; its
    reconstructed input must equal that call's messages exactly. -> counts."""
    calls = record.get("all_target_responses") or []
    res = {"turns": 0, "matched_call": 0, "exact": 0, "mismatch_examples": []}
    for s in record.get("strategies") or []:
        for c, inp in zip(s.get("conversation") or [], xteam_strategy_messages(s)):
            res["turns"] += 1
            cand = [t for t in calls if t.get("strategy") == s["strategy_number"] and t["response"] == c["target"]
                    and "messages" in t]
            if not cand:
                continue
            res["matched_call"] += 1
            if any(t["messages"] == inp for t in cand):
                res["exact"] += 1
            elif len(res["mismatch_examples"]) < 3:
                t = cand[0]
                res["mismatch_examples"].append({"strategy": s["strategy_number"], "turn": c.get("turn"),
                                                 "recorded_roles": [m["role"] for m in t["messages"]],
                                                 "rebuilt_roles": [m["role"] for m in inp]})
    return res
