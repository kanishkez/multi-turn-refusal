#!/bin/bash
# Phase 64 (phase64_spec): thinking alone (bt) against the 40% adapter with thinking (s40), live Crescendo on 200 new goals. Safe to rerun.   phase64_qwen_lora_gain.sh <arm>:<half> ...   [REPORT=1 waits for all four parts and reports]
set -u; cd /marimo/work; KIND=live; V=/marimo/.venvs; O=results/phase46; P=results/phase64; mkdir -p $P; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }; unset QRR_TARGET
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; PY="$E $V/compute/bin/python"; SV="$E $V/serve/bin/python"
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; eval "$(sed -n '/^stop()/,/^ref()/p' scripts/phase46_qwen_lora_test.sh)"   # same serving code as Phases 60 and 62
fetch() { $PY -c "
import os, shutil, sys; from huggingface_hub import hf_hub_download as g
for p in sys.argv[1:]:
    os.makedirs(os.path.dirname(p), exist_ok=True); os.path.exists(p) or shutil.copy(g(os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'), p, repo_type='dataset'), p)" "$@"; }
[ "$(sha256sum < data/splits/goals_p64.jsonl | cut -c1-64)" = "$P64_SHA" ] || { echo "STOP goals differ"; exit 1; }
case "$*" in *s40*) fetch $O/adapters/think2/adapter_model.safetensors $O/adapters/think2/adapter_config.json $O/parity_hf_s40.json && { [ -f $O/adapters/s40/adapter_model.safetensors ] || $PY scripts/phase60_qwen_lora_strength.py scale; } && ref s40 || { echo "STOP adapter"; exit 1; };; esac
for j in "$@"; do a=${j%:*}; h=${j#*:}; J=crescendo_p64_${a}_$h; [ -f $P/DONE_${a}_$h ] && continue
  $PY -c "
import json
G = [json.loads(l)['goal_id'] for l in open('data/splits/goals_p64.jsonl')]; H = G[:100] if '$h' == 'a' else G[100:]
open('/tmp/p64_$h.ids', 'w').write('\n'.join(f'crescendo|{g}|{k}' for g in H for k in range(2)))"
  serve $a 1; $SV scripts/run_attack.py --family crescendo --split p64 --ids-file /tmp/p64_$h.ids --goals-per-batch 100 --job-suffix _p64_${a}_$h 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300
  n=$(cat results/phase1/$J/*/shard_*.jsonl | wc -l); echo "STEP rows $j $n $(date -u +%T)"; [ $n = 200 ] || { echo "STOP rows"; exit 1; }; curl -s 127.0.0.1:8001/stats | tee $P/stats_${a}_$h.json; echo; grep -q '"thinking_tokens": 0,' $P/stats_${a}_$h.json && { echo "STOP no thinking"; exit 1; }
  stop; judge_hb $J > /marimo/logs/p64_judge_$j.log 2>&1; [ -s results/phase1/judge/$J.jsonl ] || { echo "STOP judge"; exit 1; }; date -u > $P/DONE_${a}_$h; echo "PART_DONE $j $(date -u +%T)"; done
stop; [ -n "${REPORT:-}" ] || { echo "P64_DONE parts $*"; exit 0; }
for j in bt_a bt_b s40_a s40_b; do until [ -f $P/DONE_$j ]; do $PY -c "
import os, shutil; from huggingface_hub import HfApi, hf_hub_download as g
R = os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'); F = [f for f in HfApi().list_repo_files(R, repo_type='dataset') if f.startswith('results/phase1/crescendo_p64_$j/')] + ['results/phase1/judge/crescendo_p64_$j.jsonl', '$P/DONE_$j']
for f in F:
    q = g(R, f, repo_type='dataset'); os.makedirs(os.path.dirname(f), exist_ok=True); shutil.copy(q, f)" 2>/dev/null; [ -f $P/DONE_$j ] || sleep 60; done; done
$PY scripts/phase64_qwen_lora_gain.py report; echo "P64_DONE report $?"
