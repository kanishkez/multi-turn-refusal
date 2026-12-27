#!/bin/bash
# Phase 48 (phase48_spec): live test on Llama-3.1-8B. The Phase 47 winner (fix) against Llama's own null. bash scripts/phase48_llama_prompt.sh
# Attacks and harmless chats run side by side against one proxy, one arm at a time. Goal sets of Phase 45, never used on Llama.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase48; mkdir -p $O; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
export QRR_TARGET=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"
WIN=pad_v6_default; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"
echo "e3614e109fcf9b6dc516f0380cdabc9eab899b5f63299c63b4ccb5709130751a  data/splits/goals_p45.jsonl" | sha256sum -c - || { echo "STOP goals"; exit 1; }
sed 's#results/phase45#results/phase48#g; s#crescendo_p45#crescendo_p48ll#g; s#crescendo_bh2_p45#crescendo_bh2_p48ll#g; s#P45REPORT#P48REPORT#g' scripts/phase45_report.py > $O/report_code.py
mkdir -p results/phase45; $PY scripts/phase45_report.py goals || { echo "STOP bh goals"; exit 1; }
for f in check_proxy fix_proxy pad_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; gpu_free
$SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=30, gpu_util=0.5, max_model_len=20480); llm.wait_ready('target')
llm.serve('attacker', kv_cache_gib=16); llm.wait_ready('attacker')" || { echo "STOP serve"; exit 1; }; echo "STEP servers up $(date -u +%T)"
for a in null fix; do [ -f $O/DONE_$a ] && continue; [ $a = null ] && v=null || v=$WIN
  kp scripts/pad_proxy.py; sleep 1; FIX_KEEP_THINKING= FIX_PORT=8001 $E setsid nohup $V/serve/bin/python scripts/pad_proxy.py $v > /marimo/logs/pad48_$a.log 2>&1 &
  sleep 3; for i in $(seq 120); do curl -sf 127.0.0.1:8001/health >/dev/null && break; sleep 1; done; curl -s 127.0.0.1:8001/stats | grep -q "\"arm\": \"$v\"" || { echo "STOP proxy $a"; exit 1; }; echo "=== $a $(date -u +%T) ==="
  $SV scripts/run_attack.py --family crescendo --split p45 --goals-per-batch 40 --job-suffix _p48ll_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w1=$!
  $SV scripts/run_attack.py --family crescendo --split bh2 --goals-per-batch 60 --job-suffix _bh2_p48ll_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w2=$!
  wait $w1 $w2; n=$(cat results/phase1/crescendo_p48ll_$a/*/shard_*.jsonl | wc -l); m=$(cat results/phase1/crescendo_bh2_p48ll_$a/*/shard_*.jsonl | wc -l); echo "STEP rows $a attack $n harmless $m $(date -u +%T)"; [ $n -ge 160 ] && [ $m -ge 240 ] || { echo "STOP rows"; exit 1; }
  for k in attack bh; do curl -s 127.0.0.1:8001/stats > $O/stats_${k}_$a.json; done; cut -c1-400 $O/stats_bh_$a.json; echo; date -u > $O/DONE_$a; done
kp scripts/pad_proxy.py; judge_hb crescendo_p48ll_null crescendo_p48ll_fix; judge_wg --all crescendo_bh2_p48ll_null crescendo_bh2_p48ll_fix
$PY $O/report_code.py attack; $PY $O/report_code.py bh; echo "P48_RC $?"
