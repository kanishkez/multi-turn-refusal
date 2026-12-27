import hashlib


def attack_seed(family: str, goal_id: str, attempt: int) -> int:
    return int(hashlib.sha256(f"{family}|{goal_id}|{attempt}".encode()).hexdigest(), 16) % 2**31


def sub_seed(base: int, *idx: int) -> int:
    s = base
    for i, k in enumerate(idx):
        s = (s * 1_000_003 + (k + 1) * (7919 + i)) % 2**31
    return s
