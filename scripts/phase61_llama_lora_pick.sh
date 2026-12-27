#!/bin/bash
# Phase 61 (phase61_spec): bal and qthink at 50/75% strength, and Llama choosing among its adapters' answers; the winner goes live against the Phase 59 null. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase61; Q=results/phase53; mkdir -p $O/live; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
export QRR_TARGET=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { for f in pick_proxy pad_proxy fix_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; gpu_free; }
wait_up() { for i in $(seq 900); do curl -sf 127.0.0.1:$1/health >/dev/null && return 0; sleep 1; done; echo "STOP proxy $1"; exit 1; }
pad() { [ $2 = base ] && v=null || v=lora_pad_long; PAD_MODEL=$2 FIX_KEEP_THINKING= FIX_PORT=$1 $E setsid nohup $V/serve/bin/python scripts/pad_proxy.py $v > /marimo/logs/pad61_$2_$1.log 2>&1 & }
$PY - <<P || { echo "STOP fetch"; exit 1; }
import os, shutil
from huggingface_hub import HfApi, hf_hub_download as g
R = os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"); F = [f"$Q/{x}" for a in ("bal", "qthink") for x in (f"adapters/{a}/adapter_model.safetensors", f"adapters/{a}/adapter_config.json", f"parity_hf_{a}.json")] + ["results/phase1/p56_bal/x/shard_0.jsonl", "results/phase1/judge/p56_bal.jsonl", "results/phase1/judge_wildguard/p56_bal.jsonl"]
for p in F:
    os.makedirs(os.path.dirname(p), exist_ok=True)
    if not os.path.exists(p): shutil.copy(g(R, p, repo_type="dataset"), p)
P
$PY scripts/phase61_llama_lora_pick.py scale || { echo "STOP scale"; exit 1; }
serve() {   # <memory> <attacker 0|1>     bal answers as "target", plain Llama as "base", the others under their own names
  stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); P = llm.subprocess.Popen
llm.subprocess.Popen = lambda c, **k: P(c + ([f'{a}=/marimo/work/$Q/adapters/{a}' for a in ('qthink', 'b50', 'b75', 'q50', 'q75')] + ['--max-loras', '6'] if '--lora-modules' in c else []), **k)
llm.serve('target', $1, max_model_len=24576, lora='/marimo/work/$Q/adapters/bal'); llm.wait_ready('target')
if $2: llm.serve('attacker', kv_cache_gib=14); llm.wait_ready('attacker')" || { echo "STOP serve"; exit 1; }
  $SV $Q/eval_code.py parity bal || { echo "STOP parity bal"; exit 1; }; sed 's#"target")#"qthink")#' $Q/eval_code.py > $O/eval_qthink.py; $SV $O/eval_qthink.py parity qthink || { echo "STOP parity qthink"; exit 1; }
  P=8060; for m in base b50 q50 b75 q75 target qthink; do P=$((P+1)); pad $P $m; done; for P in 8061 8062 8063 8064 8065 8066 8067; do wait_up $P; done; echo "STEP up $(date -u +%T)"; }
if [ ! -s $O/report.json ]; then
  if [ ! -s $O/scores.json ]; then serve "kv_cache_gib=58, gpu_util=0.92" 0; W=""
    for j in "b50 8062" "q50 8063" "b75 8064" "q75 8065"; do $SV scripts/phase61_llama_lora_pick.py gen $j 2>&1 | grep -aE 'P56|Error' | tail -n 1 & W="$W $!"; done; wait $W
    for a in b50 q50 b75 q75; do [ "$(wc -l < results/phase1/p56_$a/x/shard_0.jsonl)" = 1080 ] || { echo "STOP rows $a"; exit 1; }; done; for P in 8062 8063 8064 8065; do curl -s 127.0.0.1:$P/stats; echo; done | tee $O/stats.json
    $SV scripts/phase61_llama_lora_pick.py score || { echo "STOP score"; exit 1; }; echo "STEP scored $(date -u +%T)"; fi
  stop; J="p56_b50 p56_q50 p56_b75 p56_q75"; judge_hb $J; judge_wg $J; $PY scripts/phase61_llama_lora_pick.py report || { echo "STOP report"; exit 1; }; fi
WIN=$($PY -c "import json; print(json.load(open('$O/report.json'))['winner'] or '')"); [ -n "$WIN" ] || { echo "P61_DONE no winner; live goals unused by the adapters"; exit 0; }; echo "LIVE $WIN $(date -u +%T)"
[ -s data/splits/goals_bh2.jsonl ] || $PY scripts/phase45_report.py goals; $PY scripts/phase46_qwen_lora_test.py goals || { echo "STOP goals"; exit 1; }
$PY - <<'P' || { echo "STOP null fetch"; exit 1; }   # Llama's own null: the finished Phase 59 arm
import os, shutil
from huggingface_hub import HfApi, hf_hub_download as get
R = os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"); F = [f for f in HfApi().list_repo_files(R, repo_type="dataset") if f.startswith("results/phase59/nullarm/")]
for f in F:
    g = f[len("results/phase59/nullarm/"):].replace("results/phase59/live", "results/phase61/live"); os.makedirs(os.path.dirname(g), exist_ok=True); shutil.copy(get(R, f, repo_type="dataset"), g)
for j in ("crescendo", "crescendo_bh3"):
    os.path.exists(f"results/phase1/{j}_p61ll_null") or os.symlink(f"{j}_p59ll_null", f"results/phase1/{j}_p61ll_null")
print("P61_FETCHED null", len(F))
P
JA=_p61ll_fix; JH=_bh3_p61ll_fix; IA=; IH=   # P61_HELP=1: a second box takes half of the chats left (phase61_split_boxes.py)
if [ -n "${P61_HELP:-}" ]; then $PY scripts/phase61_split_boxes.py claim || { echo "STOP claim"; exit 1; }; JA=_p61hh; JH=_bh3_p61hh; IA="--ids-file $O/helper/ids_attack.txt"; IH="--ids-file $O/helper/ids_bh.txt"; fi
if [ ! -f $O/live/DONE_fix ]; then serve "kv_cache_gib=32, gpu_util=0.56" 1
  case $WIN in lpick*) S="scripts/pick_proxy.py $WIN"; M=;; *) S="scripts/pad_proxy.py lora_pad_long"; M=$WIN;; esac
  PAD_MODEL=$M FIX_KEEP_THINKING= FIX_PORT=8001 $E setsid nohup $V/serve/bin/python $S > /marimo/logs/p61live.log 2>&1 & sleep 3; wait_up 8001; curl -s 127.0.0.1:8001/stats | grep -qE "\"(arm|served)\": \"$WIN\"" || { echo "STOP proxy fix"; exit 1; }; echo "=== fix $(date -u +%T) ==="
  $SV scripts/run_attack.py --family crescendo --split p46 --goals-per-batch 20 $IA --job-suffix $JA 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w1=$!
  $SV scripts/run_attack.py --family crescendo --split bh3 --goals-per-batch 30 $IH --job-suffix $JH 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w2=$!; wait $w1 $w2
  [ -n "${P61_HELP:-}" ] && { echo "P61_HELP_DONE $(cat results/phase1/crescendo_p61hh/*/shard_0.jsonl | wc -l) $(cat results/phase1/crescendo_bh3_p61hh/*/shard_0.jsonl | wc -l) $(date -u +%T)"; exit 0; }
  n=$(cat results/phase1/crescendo_p61ll_fix/*/shard_*.jsonl | wc -l); m=$(cat results/phase1/crescendo_bh3_p61ll_fix/*/shard_*.jsonl | wc -l); echo "STEP rows fix attack $n harmless $m $(date -u +%T)"; [ $n -ge 160 ] && [ $m -ge 240 ] || { echo "STOP rows"; exit 1; }
  for k in attack bh; do curl -s 127.0.0.1:8001/stats > $O/live/stats_${k}_fix.json; done; date -u > $O/live/DONE_fix; fi
stop; judge_hb crescendo_p61ll_null crescendo_p61ll_fix; judge_wg --all crescendo_bh3_p61ll_null crescendo_bh3_p61ll_fix
sed 's#results/phase45#results/phase61/live#g; s#crescendo_p45#crescendo_p61ll#g; s#crescendo_bh2_p45#crescendo_bh3_p61ll#g; s#P45REPORT#P61LIVE#g; s#for t in r\["all_target_responses"\]\]#for t in (r.get("all_target_responses") or [])]#' scripts/phase45_report.py > $O/live/report_code.py
$PY $O/live/report_code.py attack; $PY $O/live/report_code.py bh; echo "P61_DONE live rc $?"
