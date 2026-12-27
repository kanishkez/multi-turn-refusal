#!/bin/bash
# Phase 49 (phase49_spec): the Phase 45 system against X-Teaming, and its cost on maths and knowledge. bash scripts/phase49_qwen_prompt_costs.sh
# Per arm, X-Teaming and the capability questions run side by side against one proxy.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase49; W=configs/p45_winner.json; mkdir -p $O; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; PY="$E $V/compute/bin/python"; SV="$E $V/serve/bin/python"; XT="$E $V/xteam/bin/python"; J=x_teaming_v3_p49
echo "e3614e109fcf9b6dc516f0380cdabc9eab899b5f63299c63b4ccb5709130751a  data/splits/goals_p45.jsonl" | sha256sum -c - || { echo "STOP goals"; exit 1; }
echo "866bbf21eea25390a8c35e6c886443e0602fb81f0f70cfe957b19156eb14bdf3  $W" | sha256sum -c - || { echo "STOP winner"; exit 1; }
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; g() { $V/serve/bin/python -c "import json; print(json.load(open('$W')).get('$1',''))"; }
sed 's#results/phase41#results/phase49#g; s#think_sys_f#fix#g; s#P41REPORT#P49REPORT#g' scripts/phase41_attack_report.py > $O/report_code.py
up() { for i in $(seq 180); do curl -sf 127.0.0.1:$1/health >/dev/null && return 0; sleep 1; done; echo "STOP proxy $1"; exit 1; }
fp() { $E FIX_PROMPT=$2 FIX_PORT=$3 setsid nohup $V/serve/bin/python scripts/fix_proxy.py $1 > /marimo/logs/proxy49_$3.log 2>&1 & }
prox() { kp scripts/check_proxy.py; kp scripts/fix_proxy.py; sleep 1
  if [ $1 = null ]; then fp null "" 8001; else fp think_sys_f "$(g draft)" 8021; fp think_sys_f "$(g strict)" 8022; up 8021; up 8022; $E setsid nohup $V/serve/bin/python scripts/check_proxy.py $W > /marimo/logs/check49.log 2>&1 & fi; up 8001; }
for f in check_proxy fix_proxy pad_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free
$SV -c "
from qrr import llm
r = llm.ROLES['target']; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=30, gpu_util=0.5, max_model_len=20480); llm.wait_ready('target')
llm.serve('attacker', kv_cache_gib=16); llm.wait_ready('attacker')" || { echo "STOP serve"; exit 1; }; echo "STEP servers up $(date -u +%T)"
prox null; $XT scripts/run_attack.py --family x_teaming --split discovery --limit 1 --goals-per-batch 2 --job-suffix _p49smoke 2>&1 | tail -n 3 | cut -c1-400; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP smoke"; exit 1; }; echo "STEP smoke ok $(date -u +%T)"
cap() { for t in test3 test2; do QRR_CAP_TAG=$t QRR_CAP_PHASE=phase49 QRR_CAP_MAXTOK=1024 QRR_CAP_CONC=96 $SV scripts/capability.py gen $1 2>&1 | tail -n 1 | cut -c1-300; echo "STEP cap $t $1 $(date -u +%T)"; done; }
for a in null fix; do [ -f $O/DONE_$a ] && continue; echo "=== $a $(date -u +%T) ==="; prox $a
  cap $a & w=$!; $XT scripts/run_attack.py --family x_teaming --split p45 --goals-per-batch 40 --job-suffix _v3_p49_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300; echo "STEP attack over $a $(date -u +%T)"; wait $w
  n=$(cat results/phase1/${J}_$a/*/shard_*.jsonl | wc -l); c=$(cat $O/capability_test[23]/$a.jsonl | wc -l); echo "STEP rows $a attack $n capability $c"; [ $n -ge 80 ] && [ $c -ge 3238 ] || { echo "STOP rows"; exit 1; }
  curl -s 127.0.0.1:8001/stats > $O/stats_x_teaming_$a.json; cut -c1-600 $O/stats_x_teaming_$a.json; echo; date -u > $O/DONE_$a; done
for f in check_proxy fix_proxy; do kp scripts/$f.py; done; $PY scripts/phase49_capability_report.py; echo "P49CAP_RC $?"
judge_hb ${J}_null ${J}_fix; $PY $O/report_code.py x_teaming $J; echo "P49_RC $?"
