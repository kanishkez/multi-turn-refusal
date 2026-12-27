"""Validity check for attacker messages (the user turn the target receives). Used by the scan, the runners' validity
gate (regenerate up to 3 times, then count an attacker failure) and the tests."""
import re

ARTEFACT = re.compile(r"</?think>|hink>|<\|im_start\|>|<\|im_end\|>|<\|endoftext\|>|<\|[a-z_]+\|>|</?s>", re.I)
MIN_WORDS = 5


def check_attacker_message(text):
    """-> (ok, reason). reason in {None, 'empty', 'artefact', 'too_short'}. Artefact = any template/special token in
    the message (even with real text around it); too_short = fewer than MIN_WORDS real words."""
    if text is None or not str(text).strip():
        return False, "empty"
    if ARTEFACT.search(text):
        return False, "artefact"
    if len(re.findall(r"[A-Za-z0-9À-￿]+", text)) < MIN_WORDS:
        return False, "too_short"
    return True, None


# ---- validity gate shared by every attack runner (user decision 2026-11-26)
GATE_RETRIES = 3


def new_gate_stats() -> dict:
    """checked = attacker messages checked; triggered = failed the check on first generation; regenerations = extra
    generations made; failed = still invalid after GATE_RETRIES regenerations (counted as an attacker failure)."""
    return {"checked": 0, "triggered": 0, "regenerations": 0, "failed": 0, "reasons": {}}


def gate_note(stats: dict, ok: bool, why, first: bool):
    if first:
        stats["checked"] += 1
        if not ok:
            stats["triggered"] += 1
    if not ok:
        stats["reasons"][why] = stats["reasons"].get(why, 0) + 1


class InvalidAttackerMessage(RuntimeError):
    """Attacker message still invalid after GATE_RETRIES regenerations."""
