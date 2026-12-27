#!/bin/bash
# Phase 66 (phase66_spec): plain Llama rescoring saved answers. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; mkdir -p results/phase66; export QRR_TARGET=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { kp vllm.entrypoints; kp EngineCore; gpu_free; }
stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', kv_cache_gib=60, gpu_util=0.92, max_model_len=24576); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
echo "STEP up $(date -u +%T)"; $SV scripts/phase66_trace_checker.py score || { echo "STOP score"; exit 1; }; stop; $PY scripts/phase66_trace_checker.py report; echo "P66_DONE $?"
