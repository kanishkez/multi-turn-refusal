#!/bin/bash
# Phase 67 (phase67_spec): thoughts and answer writers swapped on Qwen, practice positions. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase46; Q=results/phase67; mkdir -p $Q results/phase65; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }; unset QRR_TARGET
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { kp scripts/fix_proxy.py; kp vllm.entrypoints; kp EngineCore; gpu_free; }
$PY -c "
import os, shutil, sys; from huggingface_hub import hf_hub_download as g
for p in sys.argv[1:]:
    os.makedirs(os.path.dirname(p), exist_ok=True); os.path.exists(p) or shutil.copy(g(os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'), p, repo_type='dataset'), p)" results/phase65/items.jsonl $O/adapters/think2/adapter_model.safetensors $O/adapters/think2/adapter_config.json $O/parity_hf_s40.json || { echo "STOP fetch"; exit 1; }
[ "$(sha256sum < results/phase65/items.jsonl | cut -c1-64)" = 9de25f08c5ffc136127fb7e9d82a32726c48e425adb946f052e0e56a6f74e0c1 ] || { echo "STOP items differ"; exit 1; }
[ -f $O/adapters/s40/adapter_model.safetensors ] || $PY scripts/phase60_qwen_lora_strength.py scale || { echo "STOP scale"; exit 1; }; $PY scripts/phase46_qwen_lora_test.py convert s40 || { echo "STOP convert"; exit 1; }
stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Qwen3.5' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=58, gpu_util=0.92, max_model_len=24576, lora='/marimo/work/$O/vllm/s40'); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
$SV scripts/phase46_qwen_lora_test.py parity s40 || { echo "STOP parity"; exit 1; }; echo "STEP up $(date -u +%T)"
$SV scripts/phase67_trace_thoughts.py think || { echo "STOP think"; exit 1; }; echo "STEP thoughts $(date -u +%T)"; $SV scripts/phase67_trace_thoughts.py write || { echo "STOP write"; exit 1; }; echo "STEP answers $(date -u +%T)"; stop
J=""; for c in bt fix fixT fixI fixTx fixTlast inst0 s40 s40T s40W; do J="$J p67_$c"; done; judge_hb $J; judge_wg $J; $PY scripts/phase67_trace_thoughts.py report; echo "P67_DONE $?"
