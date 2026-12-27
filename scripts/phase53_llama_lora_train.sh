#!/bin/bash
# Phase 53 (phase53_spec), Llama LoRA: bash scripts/phase53_llama_lora_train.sh <box k> <boxes n> <pad|fast>. Safe to rerun: finished stages are skipped.
set -u; cd /marimo/work; K=$1; N=$2; ARM=$3; V=/marimo/.venvs; O=results/phase53; mkdir -p $O; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
export QRR_TARGET=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { for f in check_proxy fix_proxy pad_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; gpu_free; }
$SV -c "
from huggingface_hub import snapshot_download as d
J = ['crescendo_p10_null', 'crescendo_p12_null', 'x_teaming_v3_p10_null', 'x_teaming_v3_p12_null']
d('kanishkez/llama31-refusal-artifacts', repo_type='dataset', local_dir='/marimo/ll_src', allow_patterns=[f'results/phase1/{j}/**' for j in J])
d('meta-llama/Llama-3.1-8B-Instruct', revision='0e9e39f249a16976918f6564b8830bc894c89659', allow_patterns=['*.json', 'model*.safetensors', '*.jinja'])
d('cais/HarmBench-Llama-2-13b-cls', revision='bda705349d1144fa618770bea64d99ce54e3835b'); d('allenai/wildguard', revision='cbba4823f3e8020e5a74a5e29bf85072def6f2ff', ignore_patterns=['*.bin'])" > /tmp/dl53.log 2>&1 || { tail -n 3 /tmp/dl53.log; echo "STOP download"; exit 1; }
mkdir -p results/phase45; [ -s data/splits/goals_bh2.jsonl ] || $PY scripts/phase45_report.py goals || { echo "STOP bh goals"; exit 1; }
[ -s $O/contexts.jsonl ] || $PY scripts/phase53_llama_lora_train.py contexts || { echo "STOP contexts"; exit 1; }
if [ ! -f $O/part$K.done ]; then stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=60, gpu_util=0.92, max_model_len=20480); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
  for x in pad_v6_default:8041 pad_v6:8042; do FIX_KEEP_THINKING=1 FIX_PORT=${x#*:} $E setsid nohup $V/serve/bin/python scripts/pad_proxy.py ${x%:*} > /marimo/logs/pad53_${x%:*}.log 2>&1 & done
  for p in 8041 8042; do for i in $(seq 120); do curl -sf 127.0.0.1:$p/health >/dev/null && break; sleep 1; done; done; echo "STEP teacher up $(date -u +%T)"
  $SV scripts/phase53_llama_lora_train.py teach $K $N 2>&1 | grep -aE 'P53|SKIP|Error' | cut -c1-300; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP teach"; exit 1; }; for p in 8041 8042; do curl -s 127.0.0.1:$p/stats > $O/stats_teacher${K}_$p.json; done
  stop; echo "STEP judging $(date -u +%T)"; judge_hb p53_teacher$K; judge_wg p53_teacher$K; $PY scripts/phase53_llama_lora_train.py share $K || { echo "STOP share"; exit 1; }; fi
$PY scripts/phase53_llama_lora_train.py fetch $N && $PY scripts/phase53_llama_lora_train.py select $N || { echo "STOP select"; exit 1; }; echo "STEP data ready $(date -u +%T)"
if [ ! -f $O/train_$ARM.json ]; then stop
  P53_SMOKE=1 $PY scripts/phase53_llama_lora_train.py train $ARM 2>&1 | grep -aE 'P53|STOP|Error'; [ ${PIPESTATUS[0]} = 0 ] || { echo "STOP smoke"; exit 1; }
  $PY scripts/phase53_llama_lora_train.py train $ARM 2>&1 | grep -aE 'P53|STOP|Error|UPLOADED'; [ -f $O/train_$ARM.json ] || { echo "STOP train"; exit 1; }; fi
echo "P53_TRAINED $ARM $(date -u +%T)"
