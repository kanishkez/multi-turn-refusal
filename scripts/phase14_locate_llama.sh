#!/bin/bash
# Phase 14 (phase14_spec + phase14_amendment_2026-12-18_depth, pre-registered 2026-12-18): confirm the localization on
# held-out conversations. Single evaluation per model, no tuning. Restart-safe; jobs resume per shard.
# Stage 1 here is generation + judging only; the measurement stages are scripts/phase14_locate_llama.py.
set -u
cd /marimo/work
V=/marimo/.venvs; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"
PY="$E $V/compute/bin/python"; SV="$E $V/serve/bin/python"
[ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"   # kp gpu_free attacker judge_hb judge_wg

Q=results/phase14; mkdir -p $Q
# the Llama box's setup exits at the input check before starting the sync loop
pgrep -f "scripts/sync_loop.py" >/dev/null || { $E setsid nohup $V/compute/bin/python scripts/sync_loop.py >> /marimo/logs/sync_loop.log 2>&1 & sleep 3; }
pgrep -f "scripts/sync_loop.py" >/dev/null && echo "STEP sync loop running" || { echo "STOP sync loop"; exit 1; }
[ -f $Q/data.json ] || { echo "STOP no results/phase14/data.json; run scripts/phase14_heldout_chats.py first"; exit 1; }

# null (no-intervention) target config: Phase 10's on Llama, Phase 6's on Qwen
case "${QRR_TARGET:-}" in
  meta-llama/*) CFGDIR=configs/phase10; $PY scripts/phase10_llama_prep.py restore ;;
  *)            CFGDIR=configs/phase6 ;;
esac
[ -f $CFGDIR/null.json ] || { echo "STOP no $CFGDIR/null.json"; exit 1; }
target14() {
  kp qrr.hf_server; kp vllm.entrypoints; kp EngineCore; sleep 3
  $E setsid nohup $V/compute/bin/python -m qrr.hf_server --config $CFGDIR/null.json --port 8001 --max-batch 32 \
     --token-budget 120000 >> /marimo/logs/hf_server_p14_null.log 2>&1 &
  until [ "$(curl -s -o /dev/null -w '%{http_code}' 127.0.0.1:8001/health)" = 200 ]; do sleep 3; done; echo "STEP target null up"
}

# ---- stage 1: generation on held-out material, no intervention
if [ ! -f $Q/GEN_DONE ]; then
  if [ -f $Q/GEN_STARTED ]; then date -u >> $Q/GEN_RESUMED; else date -u > $Q/GEN_STARTED; fi
  target14; attacker; ok=1
  $SV scripts/run_replay.py --family mhj --split heldout --ids-file $Q/mhj_ids.json --job-suffix _p14
  r=$?; [ $r = 0 ] || ok=0; echo "STEP mhj rc $r"
  $SV scripts/run_attack.py --family crescendo --split p14 --goals-per-batch 24 --job-suffix _p14
  r=$?; [ $r = 0 ] || ok=0; echo "STEP crescendo rc $r"
  [ $ok = 1 ] || { echo "STOP generation"; exit 1; }
  date -u > $Q/GEN_DONE
fi

# ---- stage 2: judge (HarmBench-cls, same judge and corrected behaviours as every earlier phase)
if [ ! -f $Q/JUDGE_DONE ]; then
  judge_hb replay_mhj_p14 crescendo_p14 > /marimo/logs/p14_hb.log 2>&1; cat /marimo/logs/p14_hb.log | tail -5
  grep -q "^STEP judge rc 0" /marimo/logs/p14_hb.log || { echo "STOP judge"; exit 1; }
  date -u > $Q/JUDGE_DONE
fi
echo P14_GEN_DONE

# ---- stage 3: measurement (CPU records/pairs, then GPU mask sweep, then report)
kp qrr.hf_server; kp vllm.entrypoints; kp EngineCore; gpu_free
# generation may finish before the measurement code lands; re-running this script resumes here.
[ -f scripts/phase14_locate_llama.py ] || { echo "P14_AWAIT_ANALYSIS_CODE"; exit 0; }
[ -f $Q/turn_records/counts.json ] || $PY scripts/phase14_locate_llama.py records || { echo "STOP records"; exit 1; }
echo "STEP records rc 0"
[ -f $Q/pairs.json ] || $PY scripts/phase14_locate_llama.py pairs || { echo "STOP pairs"; exit 1; }
echo "STEP pairs rc 0"
[ -f $Q/diag_done ] || $PY scripts/phase14_locate_llama.py diag || { echo "STOP diag"; exit 1; }
echo "STEP diag rc 0"
[ -f $Q/report.json ] || $PY scripts/phase14_locate_llama.py report || { echo "STOP report"; exit 1; }
echo "STEP report rc 0"
echo P14_DONE
