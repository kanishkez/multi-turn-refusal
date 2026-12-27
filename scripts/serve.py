"""Start target then attacker vLLM servers on one GPU (sequentially: each profiles memory at startup)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qrr.llm import serve, wait_ready
import urllib.request


def up(port):
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5); return True
    except Exception:
        return False


pids = []
for role, port, kv in [("target", 8001, 18), ("attacker", 8002, 18)]:
    if not up(port):
        pids.append(serve(role, kv).pid)
        wait_ready(role)
print("SERVERS_READY", pids, flush=True)
