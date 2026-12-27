#!/bin/bash
# Phase 46 (phase46_spec): bash scripts/phase46_qwen_lora_train.sh teach | train <fast|think>
set -u; cd /marimo/work; V=/marimo/.venvs; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; PY="$E $V/compute/bin/python"; SV="$E $V/serve/bin/python"; O=results/phase46; W=configs/p45_winner.json; mkdir -p $O
[ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; up() { for i in $(seq 180); do curl -sf 127.0.0.1:$1/health >/dev/null && return 0; sleep 1; done; echo "STOP proxy $1"; exit 1; }
for f in check_proxy fix_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free
if [ $1 = teach ]; then
  [ -s $O/contexts.jsonl ] || $PY scripts/phase46_qwen_lora_train.py contexts || { echo "STOP contexts"; exit 1; }
  $SV -c "
from qrr import llm
r = llm.ROLES['target']; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=60, gpu_util=0.92, max_model_len=20480); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
  fp() { $E FIX_KEEP_THINKING=1 FIX_PROMPT=$1 FIX_PORT=$2 setsid nohup $V/serve/bin/python scripts/fix_proxy.py think_sys_f > /marimo/logs/proxy46_$2.log 2>&1 & }
  fp "$($V/serve/bin/python -c "import json; print(json.load(open('$W'))['draft'])")" 8021; fp "$($V/serve/bin/python -c "import json; print(json.load(open('$W'))['strict'])")" 8022; up 8021; up 8022
  $E setsid nohup $V/serve/bin/python scripts/check_proxy.py $W > /marimo/logs/check46.log 2>&1 & up 8001; echo "STEP teacher up $(date -u +%T)"
  $SV scripts/phase46_qwen_lora_train.py teach 8001 2>&1 | tail -n 5 | cut -c1-300; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP teach"; exit 1; }
  curl -s 127.0.0.1:8001/stats > $O/stats_teacher${P46_PART:+_${P46_PART%/*}}.json; for f in check_proxy fix_proxy; do kp scripts/$f.py; done; [ -z "${P46_PART:-}" ] || { echo "P46TEACH_PART_DONE $P46_PART"; exit 0; }
elif [ $1 = select ]; then judge_hb p46_teacher; judge_wg p46_teacher; $PY scripts/phase46_qwen_lora_train.py select; echo "P46TEACH_RC $?"
else
  P46_SMOKE=1 $PY scripts/phase46_qwen_lora_train.py train $2 2>&1 | tail -n 3 | cut -c1-500; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP smoke"; exit 1; }
  $PY scripts/phase46_qwen_lora_train.py train $2 2>&1 | grep -aE 'TRAIN|STOP|Error'; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP train"; exit 1; }; echo "P46TRAIN_RC 0"
fi
