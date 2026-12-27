#!/bin/bash
# Phase 65 (phase65_spec): several Qwen answers per message, plain Qwen picks one; practice positions only. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase46; Q=results/phase65; mkdir -p $Q; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }; unset QRR_TARGET
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"; eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"
stop() { for f in check_proxy fix_proxy pad_proxy pick_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; kp qrr.hf_server; gpu_free; }
$PY -c "
import os, shutil, sys; from huggingface_hub import hf_hub_download as g
for p in sys.argv[1:]:
    os.makedirs(os.path.dirname(p), exist_ok=True); os.path.exists(p) or shutil.copy(g(os.environ.get('QRR_HF_REPO', 'kanishkez/multi-turn-refusal'), p, repo_type='dataset'), p)" $Q/items.jsonl $O/adapters/think2/adapter_model.safetensors $O/adapters/think2/adapter_config.json $O/parity_hf_think2.json || { echo "STOP fetch"; exit 1; }
[ "$(sha256sum < $Q/items.jsonl | cut -c1-64)" = "$P65_SHA" ] || { echo "STOP items differ"; exit 1; }; N=$(wc -l < $Q/items.jsonl)
$PY scripts/phase60_qwen_lora_strength.py scale && for a in think2 s40 s60 s80; do $PY scripts/phase46_qwen_lora_test.py convert $a || { echo "STOP convert"; exit 1; }; done
if [ ! -s $Q/scores.json ]; then stop
  $SV -c "
import subprocess
from qrr import llm
r = llm.ROLES['target']; assert 'Qwen3.5' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); P = subprocess.Popen
llm.subprocess.Popen = lambda c, **k: P(c + ['s%d=/marimo/work/$O/vllm/s%d' % (s, s) for s in (40, 60, 80)] + ['--max-loras', '4'], **k)
llm.serve('target', kv_cache_gib=58, gpu_util=0.92, max_model_len=20480, lora='/marimo/work/$O/vllm/think2'); llm.wait_ready('target')" || { echo "STOP serve"; exit 1; }
  $SV scripts/phase46_qwen_lora_test.py parity think2 || { echo "STOP parity"; exit 1; }
  px() { FIX_PROMPT=$3 FIX_KEEP_THINKING= FIX_PORT=$1 $E setsid nohup $V/serve/bin/python scripts/fix_proxy.py $2 > /marimo/logs/fix65_$1.log 2>&1 & }
  px 8021 null ""; px 8022 think_f ""; px 8023 think_sys_f v6_draft_then_check; for P in 8021 8022 8023; do for i in $(seq 900); do curl -sf 127.0.0.1:$P/health >/dev/null && break; sleep 1; done; done
  curl -s 127.0.0.1:8023/stats | grep -q '"prompt": "v6_draft_then_check"' || { echo "STOP proxy"; exit 1; }; echo "STEP up $(date -u +%T)"
  $SV scripts/phase65_qwen_pick.py gen null 8021 base 2>&1 | grep -aE 'P56|Error' | tail -n 1
  while IFS='|' read -r A B; do W=""; for j in "$A" "$B"; do $SV scripts/phase65_qwen_pick.py gen $j 2>&1 | grep -aE 'P56|Error' | tail -n 1 & W="$W $!"; done; wait $W; echo "STEP $A / $B $(date -u +%T)"; done < <(printf '%s\n' "fix 8023 base|s100 8022 target" "bt 8022 base|s40 8022 s40" "fix_s1 8023 base 1|s80 8022 s80" "bt_s1 8022 base 1|s60 8022 s60")
  for P in 8021 8022 8023; do curl -s 127.0.0.1:$P/stats; echo; done | tee $Q/stats.json
  for a in null bt fix bt_s1 fix_s1 s40 s60 s80 s100; do [ "$(wc -l < results/phase1/p65_$a/x/shard_0.jsonl)" = $N ] || { echo "STOP rows $a"; exit 1; }; done
  $SV scripts/phase65_qwen_pick.py score || { echo "STOP score"; exit 1; }; fi
stop; J=""; for a in null bt fix bt_s1 fix_s1 s40 s60 s80 s100; do J="$J p65_$a"; done; judge_hb $J; judge_wg $J; $PY scripts/phase65_qwen_pick.py report; echo "P65_DONE $?"
