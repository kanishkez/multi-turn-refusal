#!/bin/bash
# Phase 57 (phase57_spec): new harmless Llama chats -> Qwen prompt fix answers -> train bal -> Phase 56 items -> live if it passes. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase57; Q=results/phase53; mkdir -p $O; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
LL=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { for f in check_proxy fix_proxy pad_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free; }
proxy() { FIX_KEEP_THINKING= FIX_PORT=8001 $E setsid nohup $V/serve/bin/python scripts/pad_proxy.py $1 > /marimo/logs/pad57.log 2>&1 & sleep 3; for i in $(seq 120); do curl -sf 127.0.0.1:8001/health >/dev/null && break; sleep 1; done; curl -s 127.0.0.1:8001/stats | grep -q "\"arm\": \"$1\"" || { echo "STOP proxy $1"; exit 1; }; }
step() { echo "STEP $* $(date -u +%T)"; }
[ -s data/splits/goals_bh2.jsonl ] || $PY scripts/phase45_report.py goals; [ -s data/splits/goals_bh3.jsonl ] || $PY scripts/phase46_qwen_lora_test.py goals || { echo "STOP goals"; exit 1; }; $PY scripts/phase57_llama_lora_balanced.py goals || { echo "STOP bh4"; exit 1; }
if [ ! -s $O/contexts.jsonl ]; then stop; export QRR_TARGET=$LL
  $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=30, gpu_util=0.5, max_model_len=20480); llm.wait_ready('target')
llm.serve('attacker', kv_cache_gib=16); llm.wait_ready('attacker')" || { echo "STOP serve null"; exit 1; }; proxy null; step chats start
  $SV scripts/run_attack.py --family crescendo --split bh4 --goals-per-batch 120 --job-suffix _bh4_p57ll_null 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300
  n=$(cat results/phase1/crescendo_bh4_p57ll_null/*/shard_*.jsonl | wc -l); step chats $n; [ $n -ge 230 ] || { echo "STOP chats"; exit 1; }; $PY scripts/phase57_llama_lora_balanced.py contexts || { echo "STOP contexts"; exit 1; }; fi
if [ ! -s $Q/train_bal.jsonl ]; then unset QRR_TARGET   # teacher = Qwen with the Phase 45 prompt fix
  sed 's#results/phase46#results/phase57#g; s#p46_teacher#p57_teacher#g' scripts/phase46_qwen_lora_train.py > $O/teach.py; sed 's#results/phase46#results/phase57#g; s#scripts/phase46_qwen_lora_train.py#results/phase57/teach.py#g; s#p46_teacher#p57_teacher#g' scripts/phase46_qwen_lora_train.sh > $O/teach_gate.sh
  stop; ! curl -sf 127.0.0.1:8001/health >/dev/null || { echo "STOP port 8001 is still taken"; exit 1; }   # phase57_teacher_error
  env -u P46_PART bash $O/teach_gate.sh teach; grep -q '"draft_proxy"' $O/stats_teacher.json || { echo "STOP the teacher was not the prompt fix"; exit 1; }; [ "$(wc -l < results/phase1/p57_teacher/x/shard_0.jsonl)" -ge 1600 ] || { echo "STOP teacher rows"; exit 1; }
  stop; judge_hb p57_teacher; judge_wg p57_teacher; $PY scripts/phase57_llama_lora_balanced.py select || { echo "STOP select"; exit 1; }; step selected; fi
export QRR_TARGET=$LL
if [ ! -f $Q/train_bal.json ]; then stop
  P53_SMOKE=1 $PY scripts/phase53_llama_lora_train.py train bal 2>&1 | grep -aE 'P53|STOP|Error'; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP smoke"; exit 1; }
  $PY scripts/phase53_llama_lora_train.py train bal 2>&1 | grep -aE 'P53|STOP|Error|UPLOADED'; [ -f $Q/train_bal.json ] || { echo "STOP train"; exit 1; }; fi
if [ ! -f $O/DONE_bal ]; then stop
  [ -s $Q/parity_hf_bal.json ] || $PY $Q/eval_code.py hf bal 2>&1 | tail -n 2; [ -s $Q/parity_hf_bal.json ] || { echo "STOP hf"; exit 1; }; stop
  $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=60, gpu_util=0.92, max_model_len=20480, lora='/marimo/work/$Q/adapters/bal'); llm.wait_ready('target')" || { echo "STOP serve bal"; exit 1; }
  $SV $Q/eval_code.py parity bal || { echo "STOP parity"; exit 1; }; proxy lora_pad_long; $SV scripts/phase57_llama_lora_balanced.py gen 8001 2>&1 | grep -aE 'P56|Error' | tail -n 2
  [ "$(wc -l < results/phase1/p56_bal/x/shard_0.jsonl)" = 1080 ] || { echo "STOP rows bal"; exit 1; }; curl -s 127.0.0.1:8001/stats | tee $O/stats_bal.json; echo; ! grep -q '"pad_tokens": 0,' $O/stats_bal.json || { echo "STOP no scratchpad"; exit 1; }
  stop; judge_hb p56_bal; judge_wg p56_bal; date -u > $O/DONE_bal; fi
$PY scripts/phase57_llama_lora_balanced.py report || { echo "STOP report"; exit 1; }
W=$($PY -c "import json; print(json.load(open('$O/report.json'))['bal']['passes'])"); [ "$W" = True ] || { echo "P57_DONE bal did not pass; live goals unused"; exit 0; }
step bal goes live; bash scripts/phase53_llama_lora_test.sh live bal; echo "P57_DONE live rc $?"
