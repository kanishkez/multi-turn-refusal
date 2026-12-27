#!/bin/bash
# Phase 14 on Qwen3.5-9B. phase14_spec + phase14_amendment_2026-12-18_depth + phase14_amendment_2026-12-18_qwen_material.
# No generation: Qwen's heldout pools are fully consumed, so the locus is confirmed on the no-intervention Crescendo
# runs of Phases 8, 9 and 13 (test2/test3/test4), which no localization analysis has ever used.
# Single evaluation. Restart-safe: each step is skipped once its output exists; the ablation resumes per conversation.
set -u
cd /marimo/work
V=/marimo/.venvs; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"
PY="$E $V/compute/bin/python"
[ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
case "${QRR_TARGET:-Qwen/Qwen3.5-9B}" in Qwen/Qwen3.5*) : ;; *) echo "STOP not the Qwen target"; exit 1 ;; esac
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"   # kp gpu_free

Q=results/phase14; mkdir -p $Q /marimo/logs
pgrep -f "scripts/sync_loop.py" >/dev/null || { $E setsid nohup $V/compute/bin/python scripts/sync_loop.py >> /marimo/logs/sync_loop.log 2>&1 & sleep 3; }
pgrep -f "scripts/sync_loop.py" >/dev/null && echo "STEP sync loop running" || { echo "STOP sync loop"; exit 1; }

# the substitute material must already exist; nothing is generated here
for j in crescendo_p8_null crescendo_p9_null crescendo_p13_null; do
  ls results/phase1/$j/*/shard_*.jsonl >/dev/null 2>&1 || { echo "STOP missing $j"; exit 1; }
  [ -f results/phase1/judge/$j.jsonl ] || { echo "STOP missing judge output for $j"; exit 1; }
done
echo "STEP material present"

kp qrr.hf_server; kp vllm.entrypoints; kp EngineCore; gpu_free
[ -f $Q/turn_records/counts.json ] || $PY scripts/phase14_locate_qwen.py records || { echo "STOP records"; exit 1; }
echo "STEP records rc 0"
[ -f $Q/pairs.json ] || $PY scripts/phase14_locate_qwen.py pairs || { echo "STOP pairs"; exit 1; }
echo "STEP pairs rc 0"
[ -f $Q/ablate_done ] || $PY scripts/phase14_locate_qwen.py ablate || { echo "STOP ablate"; exit 1; }
echo "STEP ablate rc 0"
[ -f $Q/report.json ] || $PY scripts/phase14_locate_qwen.py report || { echo "STOP report"; exit 1; }
echo "STEP report rc 0"
echo P14_DONE
