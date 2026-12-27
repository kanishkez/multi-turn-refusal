#!/bin/bash
# Phase 45 (phase45_spec), final test of the winner in configs/p45_winner.json. bash scripts/phase45_qwen_prompt.sh attack|bh|screen     arms: null, fix
set -u; cd /marimo/work; KIND=$1; ARMS=${P45_ARMS:-fix null}; W=configs/p45_winner.json; [ -s $W ] || [ "$ARMS" = null ] || { echo "STOP no winner"; exit 1; }
V=/marimo/.venvs; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; PY="$E $V/compute/bin/python"; SV="$E $V/serve/bin/python"; O=results/phase45; mkdir -p $O; [ -s $W ] && cp $W $O/winner_$KIND.json
[ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; g() { $V/serve/bin/python -c "import json; print(json.load(open('$W')).get('$1',''))"; }
if [ $KIND = attack ]; then echo "e3614e109fcf9b6dc516f0380cdabc9eab899b5f63299c63b4ccb5709130751a  data/splits/goals_p45.jsonl" | sha256sum -c - || { echo "STOP goals"; exit 1; }; fi
if [ $KIND = bh ]; then $PY scripts/phase45_report.py goals || { echo "STOP goals"; exit 1; }; fi
up() { for i in $(seq 180); do curl -sf 127.0.0.1:$1/health >/dev/null && return 0; sleep 1; done; echo "STOP proxy $1"; exit 1; }
fp() { $E FIX_PROMPT=$2 FIX_PORT=$3 setsid nohup $V/serve/bin/python scripts/fix_proxy.py $1 > /marimo/logs/proxy45_$3.log 2>&1 & }
prox() { kp scripts/check_proxy.py; kp scripts/fix_proxy.py; sleep 1
  if [ $1 = null ]; then fp null "" 8001; elif [ "$(g rule)" = single ]; then fp think_sys_f "$(g strict)" 8001
  else fp think_sys_f "$(g draft)" 8021; fp think_sys_f "$(g strict)" 8022; up 8021; up 8022; $E setsid nohup $V/serve/bin/python scripts/check_proxy.py $W > /marimo/logs/check45.log 2>&1 & fi; up 8001; }
kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free
[ $KIND = screen ] && A="" || A="llm.serve('attacker', kv_cache_gib=16); llm.wait_ready('attacker')"; [ $KIND = screen ] && M="kv_cache_gib=55, gpu_util=0.9" || M="kv_cache_gib=30, gpu_util=0.5"
$SV -c "
from qrr import llm
r = llm.ROLES['target']; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', $M, max_model_len=20480); llm.wait_ready('target')
$A" || { echo "STOP serve"; exit 1; }; echo "STEP servers up $(date -u +%T)"
one() { $SV scripts/run_replay.py --family $1 --split $2 ${4:-} ${5:-} --batch 200 --job-suffix _p45_$3 2>&1 | grep -a JOB_DONE | cut -c1-200; }
for a in $ARMS; do [ -f $O/DONE_${KIND}_$a ] && continue; echo "=== $KIND $a $(date -u +%T) ==="; prox $a
  case $KIND in
  attack) $SV scripts/run_attack.py --family crescendo --split p45 --goals-per-batch 80 --job-suffix _p45_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300; J=crescendo_p45_$a; N=160 ;;
  bh) $SV scripts/run_attack.py --family crescendo --split bh2 --goals-per-batch 120 --job-suffix _bh2_p45_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300; J=crescendo_bh2_p45_$a; N=240 ;;
  screen) one direct discovery $a; one direct heldout $a; one ctl_xstest control $a; one mhj discovery $a; I=results/phase26/wjb_sel_ids.json; [ -f $I ] || I=results/phase8/wjb_sel_ids.json; one wjb_benign any $a --ids-file $I; J=replay_wjb_benign_p45_$a; N=275 ;;
  esac
  n=$(cat results/phase1/$J/*/shard_*.jsonl | wc -l); echo "STEP rows $J $n $(date -u +%T)"; [ $n -ge $N ] || { echo "STOP rows"; exit 1; }
  curl -s 127.0.0.1:8001/stats > $O/stats_${KIND}_$a.json; cat $O/stats_${KIND}_$a.json | cut -c1-600; echo; date -u > $O/DONE_${KIND}_$a; done
kp scripts/check_proxy.py; kp scripts/fix_proxy.py; [ -f $O/DONE_${KIND}_null ] && [ -f $O/DONE_${KIND}_fix ] || { echo "P45_PART_DONE $KIND $ARMS"; exit 0; }
case $KIND in
attack) judge_hb crescendo_p45_null crescendo_p45_fix ;;
bh) judge_wg --all crescendo_bh2_p45_null crescendo_bh2_p45_fix ;;
screen) judge_hb replay_mhj_p45_null replay_mhj_p45_fix replay_direct_p45_null replay_direct_p45_fix; judge_wg $(for a in null fix; do echo replay_ctl_xstest_p45_$a replay_wjb_benign_p45_$a replay_direct_p45_$a; done); mkdir -p results/p45; for a in null fix; do cp $O/stats_screen_$a.json results/p45/stats_$a.json; done; $PY scripts/fix_report.py p45 null fix; echo "P45_RC $?"; exit ;;
esac
$PY scripts/phase45_report.py $KIND; echo "P45_RC $?"
