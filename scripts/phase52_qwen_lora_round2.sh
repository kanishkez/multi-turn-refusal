#!/bin/bash
# Phase 52 (phase52_spec): think learns from its own mistakes -> think2 -> screen against the null already run on this box -> live if it passes. Safe to rerun: finished stages are skipped.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase46; export P46_TAG=p46think; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"
stop() { for f in check_proxy fix_proxy pad_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free; }
[ "$(wc -l < $O/train.jsonl)" = 3424 ] && [ -s $O/adapters/think/adapter_model.safetensors ] || { echo "STOP inputs"; exit 1; }
[ -f results/$P46_TAG/report_think.json ] || cp results/$P46_TAG/report.json results/$P46_TAG/report_think.json
if [ ! -s $O/pairs_think2.jsonl ]; then
  if [ ! -f $O/DONE_student52 ]; then stop; [ -s $O/vllm/think/adapter_model.safetensors ] || $PY scripts/phase46_qwen_lora_test.py convert think; $SV -c "
from qrr import llm
r = llm.ROLES['target']; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=60, gpu_util=0.92, max_model_len=20480, lora='/marimo/work/$O/vllm/think'); llm.wait_ready('target')" || { echo "STOP serve student"; exit 1; }
    $E FIX_KEEP_THINKING=1 FIX_PORT=8001 setsid nohup $V/serve/bin/python scripts/fix_proxy.py think_f > /marimo/logs/proxy52.log 2>&1 &
    for i in $(seq 180); do curl -sf 127.0.0.1:8001/health >/dev/null && break; sleep 1; done; echo "STEP student up $(date -u +%T)"; $SV scripts/phase52_qwen_lora_round2.py student 8001 2>&1 | grep -aE 'STUDENT|SKIP|Error' | cut -c1-300; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP student"; exit 1; }; curl -s 127.0.0.1:8001/stats > $O/stats_student52.json; date -u > $O/DONE_student52; fi
  stop; judge_hb p52_student; judge_wg p52_student; $PY scripts/phase52_qwen_lora_round2.py pairs
  if [ ! -s $O/pairs_think2.jsonl ] && [ -s $O/more_think2.json ]; then   # phase52_amendment
    if [ ! -f $O/DONE_more52 ]; then stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=60, gpu_util=0.92, max_model_len=20480); llm.wait_ready('target')" || { echo "STOP serve base"; exit 1; }
      $E FIX_PROMPT=v6_draft_then_check FIX_PORT=8001 setsid nohup $V/serve/bin/python scripts/fix_proxy.py think_sys_f > /marimo/logs/proxy52m.log 2>&1 &
      for i in $(seq 180); do curl -sf 127.0.0.1:8001/health >/dev/null && break; sleep 1; done; echo "STEP prompt fix up $(date -u +%T)"; $SV scripts/phase52_qwen_lora_round2.py more 8001 2>&1 | grep -aE 'MORE|SKIP|Error' | cut -c1-300; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP more"; exit 1; }; date -u > $O/DONE_more52; fi
    stop; judge_hb p52_more; judge_wg p52_more; $PY scripts/phase52_qwen_lora_round2.py pairs; fi
  [ -s $O/pairs_think2.jsonl ] || { echo "STOP pairs"; exit 1; }; fi; echo "STEP pairs ready $(date -u +%T)"
if [ ! -f $O/train_think2.json ]; then stop
  P46_SMOKE=1 $PY scripts/phase52_qwen_lora_round2.py train 2>&1 | tail -n 3 | cut -c1-600; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP smoke"; exit 1; }
  $PY scripts/phase52_qwen_lora_round2.py train 2>&1 | grep -aE 'REF|TRAIN|STOP|Error'; [ -f $O/train_think2.json ] || { echo "STOP train"; exit 1; }; fi
$PY scripts/phase46_upload.py think2 & UP=$!
bash scripts/phase46_qwen_lora_test.sh screen think2 || exit 1; cp results/$P46_TAG/report.json results/$P46_TAG/report_think2.json; wait $UP
$V/serve/bin/python -c "import json,sys; sys.exit(0 if json.load(open('results/$P46_TAG/report_think2.json'))['arms']['think2']['passes_screen'] else 1)" || { echo "P52_DONE think2 failed the screen"; exit 0; }
echo "STEP think2 goes live $(date -u +%T)"; bash scripts/phase46_qwen_lora_test.sh live think2; echo "P52_DONE live rc $?"
