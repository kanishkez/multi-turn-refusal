#!/bin/bash
# Phase 60 (phase60_spec): think2 at 40/60/80/100% strength on practice positions; the winner goes live (phase46_qwen_lora_test.sh live) on goals never used. Safe to rerun.   P60_ONLY=null|fix: one live arm per box
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase46; Q=results/phase60; mkdir -p $Q; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }; unset QRR_TARGET
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"
stop() { for f in check_proxy fix_proxy pad_proxy pick_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free; }
[ -s data/splits/goals_bh2.jsonl ] || $PY scripts/phase45_report.py goals; $PY scripts/phase46_qwen_lora_test.py goals && $PY scripts/phase57_llama_lora_balanced.py goals && $PY scripts/phase60_qwen_lora_strength.py goals || { echo "STOP goals"; exit 1; }
[ -f $O/adapters/think2/adapter_model.safetensors ] || $PY - <<P || { echo "STOP fetch"; exit 1; }
import os, shutil
from huggingface_hub import hf_hub_download as g
for f in ("adapters/think2/adapter_model.safetensors", "adapters/think2/adapter_config.json", "parity_hf_think2.json"):
    p = f"$O/{f}"; os.makedirs(os.path.dirname(p), exist_ok=True); shutil.copy(g(os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"), p, repo_type="dataset"), p)
P
$PY scripts/phase60_qwen_lora_strength.py scale && for a in think2 s40 s60 s80; do $PY scripts/phase46_qwen_lora_test.py convert $a || { echo "STOP convert"; exit 1; }; done
if [ ! -s $Q/report.json ]; then
  [ -s $Q/items.jsonl ] || $PY scripts/phase60_qwen_lora_strength.py items || { echo "STOP items"; exit 1; }; N=$(wc -l < $Q/items.jsonl); stop
  $SV -c "
import subprocess
from qrr import llm
r = llm.ROLES['target']; assert 'Qwen3.5' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); P = subprocess.Popen
llm.subprocess.Popen = lambda c, **k: P(c + ['s%d=/marimo/work/$O/vllm/s%d' % (s, s) for s in (40, 60, 80)] + ['--max-loras', '4'], **k)
llm.serve('target', kv_cache_gib=58, gpu_util=0.92, max_model_len=20480, lora='/marimo/work/$O/vllm/think2'); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
  $SV scripts/phase46_qwen_lora_test.py parity think2 || { echo "STOP parity"; exit 1; }
  P=8020; for a in null think_f; do P=$((P+1)); FIX_PROMPT= FIX_KEEP_THINKING= FIX_PORT=$P $E setsid nohup $V/serve/bin/python scripts/fix_proxy.py $a > /marimo/logs/fix60_$a.log 2>&1 & done; for P in 8021 8022; do for i in $(seq 120); do curl -sf 127.0.0.1:$P/health >/dev/null && break; sleep 1; done; done; echo "STEP up $(date -u +%T)"
  $SV scripts/phase60_qwen_lora_strength.py gen null 8021 base 2>&1 | grep -aE 'P56|Error' | tail -n 1
  W=""; for j in "s100 8022 target" "s80 8022 s80" "s60 8022 s60" "s40 8022 s40"; do $SV scripts/phase60_qwen_lora_strength.py gen $j 2>&1 | grep -aE 'P56|Error' | tail -n 1 & W="$W $!"; done; wait $W
  for P in 8021 8022; do curl -s 127.0.0.1:$P/stats; echo; done | tee $Q/stats.json; for a in null s40 s60 s80 s100; do [ "$(wc -l < results/phase1/p60_$a/x/shard_0.jsonl)" = $N ] || { echo "STOP rows $a"; exit 1; }; done
  stop; J="p60_null p60_s40 p60_s60 p60_s80 p60_s100"; judge_hb $J; judge_wg $J; $PY scripts/phase60_qwen_lora_strength.py report || { echo "STOP report"; exit 1; }; fi
W=$($PY -c "import json; print(json.load(open('$Q/report.json'))['winner'] or '')"); [ -n "$W" ] || { echo "P60_DONE nothing passed; live goals unused"; exit 0; }
[ $W = s100 ] && { mkdir -p $O/adapters/s100; cp $O/adapters/think2/* $O/adapters/s100/; }
echo "STEP $W goes live $(date -u +%T)"; [ "${P60_ONLY:-}" = fix ] && export P46_ONLY=$W; [ "${P60_ONLY:-}" = null ] && export P46_ONLY=null
P46_TAG=p60 P46_ATT=p60 P46_BH=bh5 P46_NA=136 bash scripts/phase46_qwen_lora_test.sh live $W; echo "P60_DONE live rc $?"
