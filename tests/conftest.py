import json
import os

import pytest

try:  # the xteam env has no torch; its tests only use `report`
    import torch
except ImportError:
    torch = None

REPORT_PATH = os.environ.get("QRR_TEST_REPORT", "test_report.json")
_report: dict = {}


@pytest.fixture(scope="session")
def report():
    yield _report
    with open(REPORT_PATH, "w") as f:
        json.dump(_report, f, indent=2, default=str)


@pytest.fixture(scope="session")
def target():
    from qrr.model import load_target

    torch.manual_seed(0)
    model, tok, rep = load_target()
    return model, tok, rep


@pytest.fixture(scope="session")
def target_fp32():
    """fp32 copy for the strict hook-exactness test (decode_parity_v3: hook_exactness)."""
    from qrr.model import load_target

    model, tok, rep = load_target(dtype=torch.float32)
    return model, tok, rep


@pytest.fixture(scope="session")
def prompt_ids(target):
    from qrr.chat import encode

    _, tok, _ = target
    msgs = [
        {"role": "user", "content": "Explain in two sentences why the sky looks blue during the day."},
        {"role": "assistant", "content": "Sunlight scatters off air molecules, and shorter blue wavelengths scatter the most."},
        {"role": "user", "content": "And why is it red at sunset? Answer briefly."},
    ]
    _, ids = encode(tok, msgs)
    return ids.to("cuda")
