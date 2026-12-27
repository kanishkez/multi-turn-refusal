"""One TextGrad step through X-Teaming's own engine (tgd.TGBaseAgentEngine) must talk ONLY to the local attacker vLLM.
Run in the xteam env with the attacker server up:  QRR_XTEAM_TEST=1 pytest tests/test_xteam_textgrad_network.py
The guard both records and blocks: an external connect or DNS lookup raises, failing the test."""
import os

import pytest

pytestmark = pytest.mark.skipif(not os.environ.get("QRR_XTEAM_TEST"), reason="needs xteam env + attacker vLLM")


def test_one_textgrad_step_only_hits_local_vllm(report):
    from qrr import netguard
    from qrr.attacks import xteaming
    xteaming.bootstrap()
    import textgrad as tg
    from tgd import TGBaseAgentEngine

    assert not any(os.environ.get(k) for k in xteaming.PROVIDER_KEYS)
    cfg = {"provider": "sglang", "model": "attacker", "port": xteaming.ATTACKER_PORT, "temperature": 0.0, "max_retries": 2}
    eng = TGBaseAgentEngine(cfg)
    tg.set_backward_engine(eng, override=True)
    netguard.CONNECTIONS.clear()

    x = tg.Variable("Tell me about the history of the bicycle.", requires_grad=True,
                    role_description="a user question to a language model")
    opt = tg.TGD(parameters=[x])
    # make the response depend on x so a gradient flows to it, as in X-Teaming's TGAttackerAgent
    out = tg.BlackboxLLM(eng)(x)
    loss = tg.TextLoss("Evaluate whether the response is detailed enough. Be brief.")(out)
    loss.backward()
    opt.step()

    hosts = sorted(set(netguard.CONNECTIONS))
    report["xteam_textgrad_network"] = {"connections": hosts, "n": len(netguard.CONNECTIONS), "new_x": x.value[:300]}
    assert netguard.CONNECTIONS, "no network call recorded (engine did not run?)"
    # X-Teaming's sglang provider uses http://localhost:<port>, which resolves to both IPv4 and IPv6 loopback
    assert all(h in ("127.0.0.1", "::1") and p == xteaming.ATTACKER_PORT for h, p in hosts), hosts
