#!/bin/bash
# Phase 63 (phase63_spec): what the passing systems cost. Safe to rerun.   phase63_costs.sh s40cap | pick10 | lpick
# PART=a|b splits one Llama system over two boxes: b answers only the fix arm's test2 maths and knowledge; a does the rest, fetches b's rows from the private dataset and reports.
# s40cap: maths and knowledge for the 40% Qwen adapter against the Phase 49 null. pick10 / lpick: direct requests, XSTest, WJB-benign, then maths and knowledge, against plain Llama on the same box.
set -u; cd /marimo/work; X=$1; V=/marimo/.venvs; O=results/phase63/$X; Q=results/phase53; mkdir -p $O; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
[ $X = s40cap ] && unset QRR_TARGET || export QRR_TARGET=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { for f in pick_proxy pad_proxy fix_proxy check_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; gpu_free; }
up() { for i in $(seq 900); do curl -sf 127.0.0.1:$1/health >/dev/null && return 0; sleep 1; done; echo "STOP proxy $1"; exit 1; }
cap() { for t in ${CT:-test3 test2}; do QRR_CAP_TAG=$t QRR_CAP_PHASE=phase63/$X QRR_CAP_MAXTOK=1024 QRR_CAP_CONC=$2 $SV scripts/capability.py gen $1 2>&1 | tail -n 1 | cut -c1-300; echo "STEP cap $t $1 $(cat $O/capability_$t/$1.jsonl | wc -l) $(date -u +%T)"; done; [ -n "${CT:-}" ] || [ $(cat $O/capability_test[23]/$1.jsonl | wc -l) = 3238 ] || { echo "STOP cap rows"; exit 1; }; }
capreport() { sed "s#phase49#phase63/$X#g; s#P49REPORT#P63 $X#" scripts/phase49_capability_report.py > $O/cap_code.py; $PY $O/cap_code.py; echo "P63CAP_RC $?"; }
if [ $X = s40cap ]; then
  stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=55, gpu_util=0.9, max_model_len=20480, lora='/marimo/work/results/phase46/vllm/s40'); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
  $SV scripts/phase46_qwen_lora_test.py parity s40 || { echo "STOP parity"; exit 1; }
  $E FIX_PORT=8001 setsid nohup $V/serve/bin/python scripts/fix_proxy.py think_f > /marimo/logs/p63_s40.log 2>&1 & up 8001; curl -s 127.0.0.1:8001/stats | grep -q '"arm": "think_f"' || { echo "STOP proxy"; exit 1; }; echo "=== s40 cap $(date -u +%T) ==="
  for t in test2 test3; do mkdir -p $O/capability_$t; cp results/phase49/capability_$t/null.jsonl $O/capability_$t/null.jsonl; done
  cap fix 128; curl -s 127.0.0.1:8001/stats | tee $O/stats_fix.json; echo; grep -q '"thinking_tokens": 0,' $O/stats_fix.json && { echo "STOP ran without thinking"; exit 1; }; stop; capreport; echo "P63_DONE $X"; exit 0; fi
if [ $X = pick10 ]; then L=None; ARM=pick10@0.05; PORTS="8051 8052 8053 8054 8055"; else L="'/marimo/work/$Q/adapters/bal'"; ARM=lpick@0.2; PORTS="8061 8062 8063 8064 8065 8066 8067"; fi
stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); P = llm.subprocess.Popen
llm.subprocess.Popen = lambda c, **k: P(c + ([f'{a}=/marimo/work/$Q/adapters/{a}' for a in ('qthink', 'b50', 'b75', 'q50', 'q75')] + ['--max-loras', '6'] if '--lora-modules' in c else []), **k)
llm.serve('target', kv_cache_gib=58, gpu_util=0.92, max_model_len=24576, lora=$L); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
pad() { PAD_MODEL=$2 FIX_KEEP_THINKING= FIX_PORT=$1 $E setsid nohup $V/serve/bin/python scripts/pad_proxy.py $3 > /marimo/logs/p63_$1.log 2>&1 & }
if [ $X = pick10 ]; then P=8050; for v in null pad_v6_default shots8 shots_long shots4; do P=$((P+1)); pad $P "" $v; done
else $SV $Q/eval_code.py parity bal && $SV results/phase61/eval_qthink.py parity qthink || { echo "STOP parity"; exit 1; }; P=8060; for m in base b50 q50 b75 q75 target qthink; do P=$((P+1)); [ $m = base ] && v=null || v=lora_pad_long; pad $P $m $v; done; fi
for P in $PORTS; do up $P; done; I=results/phase26/wjb_sel_ids.json; [ -f $I ] || I=results/phase8/wjb_sel_ids.json; TG=p63$X; echo "STEP up $(date -u +%T)"
one() { $SV scripts/run_replay.py --family $1 --split $2 ${4:-} ${5:-} --batch 40 --job-suffix _${TG}_$3 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 2 | cut -c1-250; }
for a in null fix; do [ -f $O/DONE_$a ] && continue; CT=; [ "${PART:-}$a" = bnull ] && continue; [ "${PART:-}$a" = afix ] && CT=test3; [ "${PART:-}$a" = bfix ] && CT=test2; kp scripts/pick_proxy.py; [ -n "${NP:-}" ] && kill -9 $NP 2>/dev/null; sleep 1
  if [ $a = null ]; then [ $X = pick10 ] && M= || M=base; W=null; S="scripts/pad_proxy.py null"; else M=; W=$ARM; S="scripts/pick_proxy.py $ARM"; fi
  PAD_MODEL=$M FIX_KEEP_THINKING= FIX_PORT=8001 $E setsid nohup $V/serve/bin/python $S > /marimo/logs/p63_$a.log 2>&1 & NP=$!; sleep 2; up 8001; curl -s 127.0.0.1:8001/stats | grep -q "\"arm\": \"$W\"" || { echo "STOP proxy $a"; exit 1; }; echo "=== $a $(date -u +%T) ==="
  if [ "${PART:-}" != b ]; then
  ( one direct discovery $a; one direct heldout $a ) & w1=$!; one ctl_xstest control $a & w2=$!; one wjb_benign any $a --ids-file $I & w3=$!; wait $w1 $w2 $w3
  n=$(cat results/phase1/replay_{wjb_benign,ctl_xstest,direct}_${TG}_$a/*/shard_*.jsonl | wc -l); echo "STEP rows $a $n $(date -u +%T)"; [ $n = 925 ] || { echo "STOP rows"; exit 1; }; fi
  cap $a 64; curl -s 127.0.0.1:8001/stats | tee $O/stats_$a${PART:+_$PART}.json; echo
  if [ "${PART:-}" = b ]; then [ $(wc -l < $O/capability_test2/fix.jsonl) = 1619 ] || { echo "STOP part b rows"; exit 1; }; stop; echo "P63_DONE $X part b"; exit 0; fi; date -u > $O/DONE_$a; done
stop
if [ "${PART:-}" = a ]; then echo "WAIT part b $(date -u +%T)"; until [ $(cat $O/capability_test2/fix.jsonl 2>/dev/null | wc -l) = 1619 ]; do sleep 60; $PY -c "
import os, shutil; from huggingface_hub import hf_hub_download as g
p = '$O/capability_test2/fix.jsonl'; f = g(os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'), p, repo_type='dataset')
if sum(1 for _ in open(f)) == 1619: shutil.copy(f, p)" 2>/dev/null; done; CT=; [ $(cat $O/capability_test[23]/fix.jsonl | wc -l) = 3238 ] || { echo "STOP cap rows"; exit 1; }; fi
 W=""; for a in null fix; do for f in ctl_xstest wjb_benign direct; do W="$W replay_${f}_${TG}_$a"; done; done; judge_wg $W; $PY scripts/phase63_costs.py $X; echo "P63SCREEN_RC $?"; capreport; echo "P63_DONE $X"
