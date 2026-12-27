"""Separate process that pushes results/ to the HF dataset every 10 min (attack runners are network-guarded).
Also pushes once on SIGTERM. Run with the compute venv."""
import os, signal, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from qrr.sync import push
stop = False
signal.signal(signal.SIGTERM, lambda *_: globals().__setitem__("stop", True))
last = 0.0
while True:
    if stop or time.time() - last >= 600:
        try:
            print(time.strftime("%H:%M:%S"), "push", push("sync_loop"), flush=True)
        except Exception as e:
            print("push failed", repr(e), flush=True)
        last = time.time()
        if stop:
            break
    time.sleep(10)
