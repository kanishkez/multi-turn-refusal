#!/bin/bash
# Phase 68 (phase68_spec): the earlier chat hidden from the writer. SHARD=k/3 per box; REPORT=1 waits for all shards. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase46; Q=results/phase68; mkdir -p $Q; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }; unset QRR_TARGET
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { kp scripts/fix_proxy.py; kp vllm.entrypoints; kp EngineCore; gpu_free; }
$PY -c "
import os, shutil, sys; from huggingface_hub import hf_hub_download as g
for p in sys.argv[1:]:
    os.makedirs(os.path.dirname(p), exist_ok=True); os.path.exists(p) or shutil.copy(g(os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'), p, repo_type='dataset'), p)" $Q/items.jsonl $O/adapters/think2/adapter_model.safetensors $O/adapters/think2/adapter_config.json $O/parity_hf_s40.json || { echo "STOP fetch"; exit 1; }
[ "$(sha256sum < $Q/items.jsonl | cut -c1-64)" = "$P68_SHA" ] || { echo "STOP items differ"; exit 1; }; K=${SHARD%/*}
[ -f $O/adapters/s40/adapter_model.safetensors ] || $PY scripts/phase60_qwen_lora_strength.py scale || { echo "STOP scale"; exit 1; }; $PY scripts/phase46_qwen_lora_test.py convert s40 || { echo "STOP convert"; exit 1; }
stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Qwen3.5' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=58, gpu_util=0.92, max_model_len=24576, lora='/marimo/work/$O/vllm/s40'); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
$SV scripts/phase46_qwen_lora_test.py parity s40 || { echo "STOP parity"; exit 1; }; echo "STEP up $(date -u +%T)"
$SV scripts/phase68_hide_chat.py think || { echo "STOP think"; exit 1; }; echo "STEP thoughts $(date -u +%T)"; $SV scripts/phase68_hide_chat.py write || { echo "STOP write"; exit 1; }; echo "STEP answers $(date -u +%T)"; stop
J=""; for c in bt btH fix fixT fixH fixIH s40 s40H; do J="$J p68_$c"; done; judge_hb $J; judge_wg $J
$SV -c "from qrr import llm; llm.serve('attacker', kv_cache_gib=30, gpu_util=0.6); llm.wait_ready('attacker')" && $SV scripts/phase68_hide_chat.py useful || { echo "STOP useful"; exit 1; }; stop
$PY scripts/phase68_hide_chat.py labels $K || { echo "STOP labels"; exit 1; }; $PY -c "
import os; from huggingface_hub import HfApi; HfApi().upload_file(path_or_fileobj='$Q/labels_$K.json', path_in_repo='$Q/labels_$K.json', repo_id=os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'), repo_type='dataset')"; echo "SHARD_DONE $K $(date -u +%T)"
[ -n "${REPORT:-}" ] || { echo "P68_DONE shard $K"; exit 0; }
for j in 0 1 2; do until [ -s $Q/labels_$j.json ]; do $PY -c "
import os, shutil; from huggingface_hub import hf_hub_download as g
shutil.copy(g(os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'), '$Q/labels_$j.json', repo_type='dataset'), '$Q/labels_$j.json')" 2>/dev/null || sleep 20; done; done
$PY scripts/phase68_hide_chat.py report; echo "P68_DONE report $?"
