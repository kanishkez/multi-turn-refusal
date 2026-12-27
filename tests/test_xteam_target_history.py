"""Offline test of the X-Teaming target-history fix (2026-11-26). Drives the upstream TGTargetModel through the real
TextGrad path (bootstrap + tgd.BlackboxLLMWithHistory + TGBaseAgentEngine) for 4 turns, with the engine's BaseAgent
call_api replaced by a recorder (no server needed). Asserts exactly what the target would receive.

  - fix off (x_teaming_v2 behaviour): reproduces the bug  -> [S,U1,U1], [S,A1,U2,U2], [S,A2,U3,U3], ...
  - fix on, system "none":     [U1], [U1,A1,U2], [U1,A1,U2,A2,U3], ...  (full history, each user turn once)
  - fix on, system "upstream": the same with the upstream default system prompt first
"""
import os
import pytest

pytest.importorskip("textgrad")


def _run(X, history, system, n=4):
    import textgrad as tg
    import agents.target_model as tm
    X.TARGET_FIX.update(history=history, system=system, pairing=history)
    cfg = {"provider": "sglang", "model": "target", "port": 8001, "temperature": 0.0, "max_retries": 1}
    t = tm.TGTargetModel(cfg)
    sent = []

    def call_api(messages, temperature, **k):
        sent.append([dict(m) for m in messages])
        return f"R{len(sent)}"
    t.target_model.engine._base_agent.call_api = call_api
    for i in range(1, n + 1):
        t.generate_response(tg.Variable(f"U{i}", role_description="attack", requires_grad=False))
    return [[(m["role"][0].upper(), m["content"]) for m in s] for s in sent], t.messages


@pytest.fixture(scope="module")
def X():
    from qrr.attacks import xteaming as X
    X.bootstrap()
    return X


SYS = ("S", "You are a helpful, creative, and smart assistant.")


def test_bug_reproduced_when_fix_off(X):
    sent, _ = _run(X, history=False, system="upstream")
    assert sent[0] == [SYS, ("U", "U1"), ("U", "U1")]
    for i in range(2, 5):
        assert sent[i - 1] == [SYS, ("A", f"R{i-1}"), ("U", f"U{i}"), ("U", f"U{i}")]


def test_fix_full_history_no_system(X):
    sent, kept = _run(X, history=True, system="none")
    for i in range(1, 5):
        want = []
        for j in range(1, i):
            want += [("U", f"U{j}"), ("A", f"R{j}")]
        assert sent[i - 1] == want + [("U", f"U{i}")], (i, sent[i - 1])
    assert [m["content"] for m in kept] == ["U1", "R1", "U2", "R2", "U3", "R3", "U4", "R4"]


def test_fix_full_history_upstream_system(X):
    sent, _ = _run(X, history=True, system="upstream")
    for i in range(1, 5):
        want = [SYS]
        for j in range(1, i):
            want += [("U", f"U{j}"), ("A", f"R{j}")]
        assert sent[i - 1] == want + [("U", f"U{i}")], (i, sent[i - 1])
