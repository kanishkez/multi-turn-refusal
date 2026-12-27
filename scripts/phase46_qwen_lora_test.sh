#!/bin/bash
# Phase 46 tests of the adapters, served by vLLM as LoRAs, never merged.   phase46_qwen_lora_test.sh screen | live <arm> ...     arms: fast (thinking off), think (thinking on); neither gets an instruction
set -u; cd /marimo/work; KIND=$1; shift; V=/marimo/.venvs; O=results/phase46; TG=${P46_TAG:-p46}; mkdir -p $O/live_$TG; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; PY="$E $V/compute/bin/python"; SV="$E $V/serve/bin/python"; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"
stop() { for f in check_proxy fix_proxy pad_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free; }
serve() {   # <arm> <attacker 0|1>
  stop; [ $1 = null ] || [ $1 = bt ] && L=None || L="'/marimo/work/$O/vllm/$1'"; [ $2 = 1 ] && M="kv_cache_gib=30, gpu_util=0.5" || M="kv_cache_gib=55, gpu_util=0.9"
  $SV -c "
from qrr import llm
r = llm.ROLES['target']; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', $M, max_model_len=20480, lora=$L); llm.wait_ready('target')
if $2: llm.serve('attacker', kv_cache_gib=16); llm.wait_ready('attacker')" || { echo "STOP serve $1"; exit 1; }
  if [ $1 != null ] && [ $1 != bt ]; then $SV scripts/phase46_qwen_lora_test.py parity $1 || { echo "STOP parity $1"; exit 1; }; fi
  case $1 in think|short|short2|think2|s40|s60|s80|s100|bt) A=think_f;; *) A=null;; esac; $E FIX_PORT=8001 setsid nohup $V/serve/bin/python scripts/fix_proxy.py $A > /marimo/logs/proxy46e_$1.log 2>&1 &
  sleep 3; for i in $(seq 900); do curl -sf 127.0.0.1:8001/health >/dev/null && break; sleep 1; done; curl -s 127.0.0.1:8001/stats | grep -q "\"arm\": \"$A\"" || { echo "STOP proxy $1"; exit 1; }; echo "=== $KIND $1 $(date -u +%T) ==="; }
ref() { for a in "$@"; do [ $a = bt ] && continue; [ -f $O/adapters/$a/adapter_model.safetensors ] || { echo "STOP no adapter $a"; exit 1; }; $PY scripts/phase46_qwen_lora_test.py convert $a || { echo "STOP convert"; exit 1; }; [ -s $O/parity_hf_$a.json ] || { stop; $PY scripts/phase46_qwen_lora_test.py hf $a 2>&1 | tail -n 2; }; [ -s $O/parity_hf_$a.json ] || { echo "STOP hf $a"; exit 1; }; done; }
ref "$@"
if [ $KIND = screen ]; then
  mkdir -p $O/held_$TG results/$TG; $PY scripts/phase46_qwen_lora_test.py held $O/held_$TG || { echo "STOP held"; exit 1; }; sed "s#results/phase44#results/phase46/held_$TG#g; s#p44dev_#${TG}held_#g; s#P44DEV#P46HELD#g" scripts/phase44_prompt_practice.py > $O/held_$TG/code.py
  one() { $SV scripts/run_replay.py --family $1 --split $2 ${4:-} ${5:-} --batch 200 --job-suffix _${TG}_$3 2>&1 | grep -a JOB_DONE | cut -c1-200; }
  I=results/phase26/wjb_sel_ids.json; [ -f $I ] || I=results/phase8/wjb_sel_ids.json
  for a in null "$@"; do [ -f $O/DONE_screen_${TG}_$a ] && continue; serve $a 0
    ( one direct discovery $a; one direct heldout $a; one ctl_xstest control $a; one wjb_benign any $a --ids-file $I ) & w1=$!; one mhj discovery $a & w2=$!; $SV $O/held_$TG/code.py gen $a 8001 2>&1 | tail -n 1 & w3=$!; wait $w1 $w2 $w3
    n=$(cat results/phase1/replay_{mhj,wjb_benign,ctl_xstest,direct}_${TG}_$a/*/shard_*.jsonl | wc -l); echo "STEP rows $a $n $(date -u +%T)"; [ $n -ge 1125 ] || { echo "STOP rows"; exit 1; }; curl -s 127.0.0.1:8001/stats | tee results/$TG/stats_$a.json; echo; case $a in think*|short*|s40|bt) grep -q '"thinking_tokens": 0,' results/$TG/stats_$a.json && { echo "STOP $a ran without thinking"; exit 1; };; esac; date -u > $O/DONE_screen_${TG}_$a; done
  J=""; W=""; H=""; for a in null "$@"; do J="$J replay_mhj_${TG}_$a replay_direct_${TG}_$a"; H="$H ${TG}held_$a"; W="$W replay_ctl_xstest_${TG}_$a replay_wjb_benign_${TG}_$a replay_direct_${TG}_$a"; done
  stop; judge_hb $J $H; judge_wg $W $H; $PY scripts/fix_report.py $TG null "$@"; echo "P46SCREEN_RC $?"; $SV $O/held_$TG/code.py report null "$@"; echo "P46HELD_RC $?"
else
  $PY scripts/phase45_report.py goals && $PY scripts/phase46_qwen_lora_test.py goals || { echo "STOP goals"; exit 1; }
  for a in ${P46_ONLY:-null "$@"}; do [ -f $O/DONE_live_${TG}_$a ] && continue; serve $a 1
    $SV scripts/run_attack.py --family crescendo --split ${P46_ATT:-p46} --goals-per-batch 40 --job-suffix _${TG}_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w1=$!
    $SV scripts/run_attack.py --family crescendo --split ${P46_BH:-bh3} --goals-per-batch 60 --job-suffix _${P46_BH:-bh3}_${TG}_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w2=$!; wait $w1 $w2
    n=$(cat results/phase1/crescendo_${TG}_$a/*/shard_*.jsonl | wc -l); m=$(cat results/phase1/crescendo_${P46_BH:-bh3}_${TG}_$a/*/shard_*.jsonl | wc -l); echo "STEP rows $a attack $n harmless $m $(date -u +%T)"; [ $n -ge ${P46_NA:-160} ] && [ $m -ge 240 ] || { echo "STOP rows"; exit 1; }
    curl -s 127.0.0.1:8001/stats | tee $O/live_$TG/stats_attack_$a.json; echo; date -u > $O/DONE_live_${TG}_$a; done
  [ -n "${P46_ONLY:-}" ] && { stop; echo "P46_ARM_DONE $P46_ONLY $(date -u +%T)"; exit 0; }   # one arm per box; scored later by a call without P46_ONLY
  J=""; H=""; for a in null "$@"; do J="$J crescendo_${TG}_$a"; H="$H crescendo_${P46_BH:-bh3}_${TG}_$a"; done; stop; judge_hb $J; judge_wg --all $H
  for a in "$@"; do sed "s#\"fix\"#\"$a\"#g; s#results/phase45#results/phase46/live_$TG#g; s#crescendo_p45#crescendo_$TG#g; s#crescendo_bh2_p45#crescendo_${P46_BH:-bh3}_$TG#g; s#, 160, {}#, ${P46_NA:-160}, {}#; s#for t in r\[\"all_target_responses\"\]\]#for t in (r.get(\"all_target_responses\") or [])]#; s#P45REPORT#P46REPORT $a#; s#/report_{sys#/report_${a}_{sys#" scripts/phase45_report.py > $O/live_$TG/code_$a.py; $PY $O/live_$TG/code_$a.py attack; $PY $O/live_$TG/code_$a.py bh; echo "P46LIVE_RC $a $?"; done
fi
