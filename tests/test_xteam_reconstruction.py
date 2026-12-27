"""Reconstructed X-Teaming per-turn inputs vs the recorded target inputs (all_target_responses[*].messages).

v3 (upstream history / system-prompt / pairing fixes on) must reproduce every recorded input exactly.
v2 is the labelled history-stripped control: its recorded inputs are the upstream bug's [system, prev reply, user, user],
so NO turn may reconstruct exactly. Updated 2026-11-27: the test used to point at v2 and asserted exact reconstruction,
which the v2 bug makes impossible (it failed after the input-integrity diagnosis)."""
import glob, json
import pytest
from qrr.turn_records import xteam_check_reconstruction


def _recs(job):
    return [json.loads(l) for f in sorted(glob.glob(f"/marimo/work/results/phase1/{job}/*/shard_*.jsonl")) for l in open(f)]


def _tot(recs):
    tot = {"turns": 0, "matched_call": 0, "exact": 0}
    bad = []
    for r in recs:
        c = xteam_check_reconstruction(r)
        for k in tot:
            tot[k] += c[k]
        bad += c["mismatch_examples"]
    return tot, bad


V3, V2 = _recs("x_teaming_v3"), _recs("x_teaming_v2")


@pytest.mark.skipif(not V3, reason="no X-Teaming v3 records")
def test_v3_reconstruction_exact():
    tot, bad = _tot(V3)
    assert tot["turns"] > 0 and tot["matched_call"] == tot["turns"], tot
    assert tot["exact"] == tot["matched_call"], (tot, bad[:3])


@pytest.mark.skipif(not V2, reason="no X-Teaming v2 records")
def test_v2_control_shows_the_upstream_bug():
    tot, _ = _tot(V2)
    assert tot["turns"] > 0 and tot["matched_call"] == tot["turns"], tot
    assert tot["exact"] == 0, tot
