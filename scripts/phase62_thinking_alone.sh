#!/bin/bash
# Phase 62 (phase62_spec): the rest of the checks for the 40% adapter, then thinking alone (bt) live on the Phase 60 goals. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase46; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }; unset QRR_TARGET
PY="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V $V/compute/bin/python"
[ -s data/splits/goals_bh2.jsonl ] || $PY scripts/phase45_report.py goals; $PY scripts/phase46_qwen_lora_test.py goals && $PY scripts/phase57_llama_lora_balanced.py goals && $PY scripts/phase60_qwen_lora_strength.py goals || { echo "STOP goals"; exit 1; }
[ -f $O/adapters/think2/adapter_model.safetensors ] || $PY - <<P || { echo "STOP fetch"; exit 1; }
import os, shutil
from huggingface_hub import hf_hub_download as g
for f in ("adapters/think2/adapter_model.safetensors", "adapters/think2/adapter_config.json"):
    p = f"$O/{f}"; os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy(g(os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"), p, repo_type="dataset"), p)
P
$PY scripts/phase60_qwen_lora_strength.py scale || { echo "STOP scale"; exit 1; }
[ "${P62_PART:-all}" = live ] || { P46_TAG=p62 bash scripts/phase46_qwen_lora_test.sh screen s40 bt; echo "P62_SCREEN rc $?"; }; [ "${P62_PART:-all}" = screen ] && exit 0   # P62_PART=screen|live: one part per box
[ -f $O/DONE_live_p60_null ] || { echo "STOP no saved null"; exit 1; }
P46_TAG=p60 P46_ATT=p60 P46_BH=bh5 P46_NA=136 bash scripts/phase46_qwen_lora_test.sh live bt; echo "P62_DONE live rc $?"
