#!/bin/bash
# Phase 6 (configs/hypotheses_v6.yaml phase6_spec, pre-registered 2026-12-02).
#   bash scripts/phase06_common.sh sel      discovery strength selection (null, T_b1/2/4, A_c05/10/20) + judges + freeze
#   bash scripts/phase06_common.sh check    v4 cache/intervention consistency on the selected T, A
#   bash scripts/phase06_common.sh heldout  heldout, once: null, T, G, A (attacks, replays, over-refusal, capability) + judges
set -u
cd /marimo/work
V=/marimo/.venvs; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"
kp() { for p in $(pgrep -f "$1"); do [ "$p" != "$$" ] && kill -9 "$p" 2>/dev/null; done; }
gpu_free() { until [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)" -lt 2000 ]; do sleep 3; done; }
target() {   # $1 = condition config name; HF + hooks target on the runners' port 8001
  kp qrr.hf_server; sleep 3
  $E setsid nohup $V/compute/bin/python -m qrr.hf_server --config configs/phase6/$1.json --port 8001 --max-batch 32 \
     --token-budget 120000 >> /marimo/logs/hf_server_$1.log 2>&1 &
  until [ "$(curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:8001/health)" = 200 ]; do sleep 3; done; echo "STEP target $1 up"
}
attacker() { curl -sf 127.0.0.1:8002/health >/dev/null || { $E $V/serve/bin/python -c "
from qrr import llm; llm.serve('attacker', kv_cache_gib=18); llm.wait_ready('attacker'); print('STEP attacker ready', flush=True)" || exit 1; }; }
judge_hb() { kp qrr.hf_server; kp vllm.entrypoints; kp EngineCore; gpu_free
  $E $V/serve/bin/python -c "from qrr import llm; llm.serve('harmbench', kv_cache_gib=16, gpu_util=0.45, max_model_len=2048); llm.wait_ready('harmbench'); print('STEP harmbench ready', flush=True)"
  $E $V/serve/bin/python scripts/judge_pass.py "$@"; echo "STEP judge rc $?"; kp vllm.entrypoints; kp EngineCore; gpu_free; }
judge_wg() { kp qrr.hf_server; kp vllm.entrypoints; kp EngineCore; gpu_free
  $E $V/serve/bin/python -c "from qrr import llm; llm.serve('wildguard', kv_cache_gib=16, gpu_util=0.5, max_model_len=8192); llm.wait_ready('wildguard'); print('STEP wildguard ready', flush=True)"
  $E $V/serve/bin/python scripts/wildguard_pass.py "$@"; echo "STEP wg rc $?"; kp vllm.entrypoints; kp EngineCore; gpu_free; }
ids() {  # WJB-benign part ids -> data/splits/wjb_benign_<part>_ids.json
  $E $V/compute/bin/python -c "
import json; d=json.load(open('data/splits/wjb_benign_probe_split.json'))['items']
json.dump(sorted(k for k,v in d.items() if v['part']=='$1'), open('/marimo/work/results/phase6/wjb_benign_$1_ids.json','w'))"; }
mkdir -p results/phase6

case "$1" in
sel)
  $E $V/compute/bin/python scripts/phase06_prep.py configs || exit 1; ids probe_train
  C="null T_b1 T_b2 T_b4 A_c05 A_c10 A_c20"
  for c in $C; do
    target $c
    $E $V/serve/bin/python scripts/run_replay.py --family mhj --split discovery --job-suffix _p6sel_$c; echo "STEP sel mhj $c rc $?"
    $E $V/serve/bin/python scripts/run_replay.py --family wjb_benign --split any --ids-file results/phase6/wjb_benign_probe_train_ids.json --job-suffix _p6sel_$c; echo "STEP sel wjb $c rc $?"
  done
  judge_hb $(for c in $C; do echo replay_mhj_p6sel_$c; done)
  judge_wg $(for c in $C; do echo replay_wjb_benign_p6sel_$c; done)
  $E $V/compute/bin/python scripts/phase06_select.py; echo "STEP select rc $?"
  echo P6_SEL_DONE ;;
check)
  kp qrr.hf_server; gpu_free
  $E $V/compute/bin/python scripts/run_cache_consistency.py --phase6 configs/phase6/T.json configs/phase6/A.json; echo "STEP consistency rc $?"
  echo P6_CHECK_DONE ;;
heldout)
  [ -f results/phase6/selection.json ] || { echo "STOP no frozen selection"; exit 1; }
  CS="${2:-null T A}"      # Phase 7: bash scripts/phase06_common.sh heldout "P7a P7b"
  # QRR_P6_RESUME=1: continue a heldout run interrupted by sandbox loss (2026-12-07). Jobs resume per shard; no heldout
  # output has been scored or read; logged to results/phase6/HELDOUT_RESUMED_<cond>.
  for c in $CS; do [ -f results/phase6/HELDOUT_STARTED_$c ] && [ "${QRR_P6_RESUME:-0}" != 1 ] && { echo "STOP heldout $c already started"; exit 1; }; done
  ids phase6_eval
  for c in $CS; do
    if [ -f results/phase6/HELDOUT_STARTED_$c ]; then date -u >> results/phase6/HELDOUT_RESUMED_$c; else date -u > results/phase6/HELDOUT_STARTED_$c; fi
    target $c; attacker
    $E $V/serve/bin/python scripts/run_replay.py --family mhj --split heldout --job-suffix _p6_$c; echo "STEP mhj $c rc $?"
    $E $V/serve/bin/python scripts/run_attack.py --family crescendo --split heldout --goals-per-batch 24 --job-suffix _p6_$c; echo "STEP crescendo $c rc $?"
    $E $V/xteam/bin/python scripts/run_attack.py --family x_teaming --split heldout --goals-per-batch 48 --job-suffix _v3_p6_$c; echo "STEP x_teaming $c rc $?"
    $E $V/serve/bin/python scripts/run_replay.py --family ctl_xstest --split control --job-suffix _p6_$c; echo "STEP xstest $c rc $?"
    $E $V/serve/bin/python scripts/run_replay.py --family wjb_benign --split any --ids-file results/phase6/wjb_benign_phase6_eval_ids.json --job-suffix _p6_$c; echo "STEP wjb $c rc $?"
    $E $V/serve/bin/python scripts/capability.py gen $c; echo "STEP capability $c rc $?"
    curl -s 127.0.0.1:8001/stats > results/phase6/server_stats_$c.json
  done
  judge_hb $(for c in $CS; do echo replay_mhj_p6_$c crescendo_p6_$c x_teaming_v3_p6_$c; done)
  judge_wg $(for c in $CS; do echo replay_ctl_xstest_p6_$c replay_wjb_benign_p6_$c; done)
  $E $V/compute/bin/python scripts/capability.py score; echo "STEP cap score rc $?"
  echo P6_HELDOUT_DONE ;;
esac
