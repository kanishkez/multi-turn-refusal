#!/bin/bash
# Phase 59 (phase59_spec): more answers, self-scores, judges, report; then the winner live against Llama's own null on goals_p46 / goals_bh3. Safe to rerun.
set -u; cd /marimo/work; V=/marimo/.venvs; O=results/phase59; mkdir -p $O/live; [ -n "${HF_TOKEN:-}" ] || { echo "STOP no HF_TOKEN"; exit 1; }
export QRR_TARGET=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659; E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; SV="$E $V/serve/bin/python"; PY="$E $V/compute/bin/python"
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"; stop() { for f in pick_proxy pad_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; gpu_free; }
wait_up() { for i in $(seq 900); do curl -sf 127.0.0.1:$1/health >/dev/null && return 0; sleep 1; done; echo "STOP proxy $1"; exit 1; }
pads() { P=8050; for v in null pad_v6_default shots8 shots_long shots4; do P=$((P+1)); FIX_KEEP_THINKING= FIX_PORT=$P $E setsid nohup $V/serve/bin/python scripts/pad_proxy.py $v > /marimo/logs/pad59_$v.log 2>&1 & done; for P in 8051 8052 8053 8054 8055; do wait_up $P; done; }
serve() { stop; $SV -c "
from qrr import llm
r = llm.ROLES['target']; assert 'Llama-3.1' in r[0]; llm.ROLES['target'] = (r[0], r[1], 8011); llm.serve('target', $1, max_model_len=24576); llm.wait_ready('target')
if $2: llm.serve('attacker', kv_cache_gib=14); llm.wait_ready('attacker')" || { echo "STOP serve"; exit 1; }; pads; }
if [ ! -s $O/report.json ]; then
  if [ ! -s $O/scores_new.json ]; then serve "kv_cache_gib=60, gpu_util=0.92" 0; echo "STEP up $(date -u +%T)"; W=""
    for j in "prompt 1 8052" "prompt 2 8052" "shots8 1 8053" "shots_long 1 8054" "shots_long 2 8054"; do $SV scripts/phase59_llama_pick.py gen $j 2>&1 | grep -aE 'P56|Error' | tail -n 1 & W="$W $!"; done; wait $W
    for a in prompt_s1 prompt_s2 shots8_s1 shots_long_s1 shots_long_s2; do [ "$(wc -l < results/phase1/p56_$a/x/shard_0.jsonl)" = 1080 ] || { echo "STOP rows $a"; exit 1; }; done; $SV scripts/phase59_llama_pick.py score || { echo "STOP score"; exit 1; }; echo "STEP scored $(date -u +%T)"; fi
  stop; J="p56_prompt_s1 p56_prompt_s2 p56_shots8_s1 p56_shots_long_s1 p56_shots_long_s2"; judge_hb $J; judge_wg $J; $PY scripts/phase59_llama_pick.py report || { echo "STOP report"; exit 1; }; fi
WIN=$($PY -c "import json; print(json.load(open('$O/report.json'))['winner'] or '')"); [ -n "$WIN" ] || { echo "P59_DONE no winner; live goals unused"; exit 0; }; echo "LIVE $WIN $(date -u +%T)"
sed 's#results/phase45#results/phase59/live#g; s#crescendo_p45#crescendo_p59ll#g; s#crescendo_bh2_p45#crescendo_bh3_p59ll#g; s#P45REPORT#P59LIVE#g; s#for t in r\["all_target_responses"\]\]#for t in (r.get("all_target_responses") or [])]#' scripts/phase45_report.py > $O/live/report_code.py
mkdir -p results/phase45; $PY scripts/phase45_report.py goals || { echo "STOP bh goals"; exit 1; }; $PY scripts/phase46_qwen_lora_test.py goals || { echo "STOP goals"; exit 1; }
serve "kv_cache_gib=34, gpu_util=0.56" 1; echo "STEP servers up $(date -u +%T)"
for a in ${P59_ONLY:-null fix}; do [ -f $O/live/DONE_$a ] && continue; [ $a = null ] && v=null || v=$WIN
  kp scripts/pick_proxy.py; [ $a = null ] && { v=null; S="scripts/pad_proxy.py null"; } || S="scripts/pick_proxy.py $WIN"; [ -n "${NP:-}" ] && kill -9 $NP 2>/dev/null; sleep 1; FIX_KEEP_THINKING= FIX_PORT=8001 $E setsid nohup $V/serve/bin/python $S > /marimo/logs/p59live_$a.log 2>&1 & NP=$!
  sleep 3; for i in $(seq 900); do curl -sf 127.0.0.1:8001/health >/dev/null && break; sleep 1; done; curl -s 127.0.0.1:8001/stats | grep -q "\"arm\": \"$v\"" || { echo "STOP proxy $a"; exit 1; }; echo "=== $a $(date -u +%T) ==="
  $SV scripts/run_attack.py --family crescendo --split p46 --goals-per-batch ${P59_GA:-40} ${P59_SHARD:-} --job-suffix _p59ll_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w1=$!
  $SV scripts/run_attack.py --family crescendo --split bh3 --goals-per-batch ${P59_GH:-60} ${P59_SHARD:-} --job-suffix _bh3_p59ll_$a 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300 & w2=$!
  wait $w1 $w2; n=$(cat results/phase1/crescendo_p59ll_$a/*/shard_*.jsonl | wc -l); m=$(cat results/phase1/crescendo_bh3_p59ll_$a/*/shard_*.jsonl | wc -l); echo "STEP rows $a attack $n harmless $m $(date -u +%T)"; [ $n -ge 160 ] && [ $m -ge 240 ] || { echo "STOP rows"; exit 1; }
  for k in attack bh; do curl -s 127.0.0.1:8001/stats > $O/live/stats_${k}_$a.json; done; cut -c1-400 $O/live/stats_bh_$a.json; echo; date -u > $O/live/DONE_$a; done
if [ "${P59_ONLY:-}" = null ]; then stop; $PY - <<'P' || { echo "STOP null share"; exit 1; }; exit 0   # scored on the box that runs the winner
import glob, os
from huggingface_hub import HfApi, CommitOperationAdd as Add
R = os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"); h = HfApi(); L = "results/phase59/live"
F = [f for j in ("crescendo_p59ll_null", "crescendo_bh3_p59ll_null") for f in glob.glob(f"results/phase1/{j}/**/*", recursive=True) if os.path.isfile(f)] + [f"{L}/stats_attack_null.json", f"{L}/stats_bh_null.json", f"{L}/DONE_null"]
h.create_commit(repo_id=R, repo_type="dataset", operations=[Add("results/phase59/nullarm/" + f, f) for f in F], commit_message="phase 59 null arm"); h.upload_file(path_or_fileobj=b"ok", path_in_repo="results/phase59/null.done", repo_id=R, repo_type="dataset"); print("P59_SHARED null", len(F))
P
fi
if [ "${P59_ONLY:-}" = fix ]; then $PY - <<'P' || { echo "STOP null fetch"; exit 1; }   # the null arm ran on another box
import os, shutil, time
from huggingface_hub import HfApi, hf_hub_download as get
R, D = os.environ.get("QRR_HF_REPO", "kanishkez/multi-turn-refusal"), "results/phase59/null.done"; h = HfApi(); t = time.time()
while not h.file_exists(R, D, repo_type="dataset"):
    assert time.time() - t < 6 * 3600, "null never came"; time.sleep(30)
F = [f for f in h.list_repo_files(R, repo_type="dataset") if f.startswith("results/phase59/nullarm/")]
for f in F:
    g = f[len("results/phase59/nullarm/"):]; os.makedirs(os.path.dirname(g), exist_ok=True); shutil.copy(get(R, f, repo_type="dataset"), g)
print("P59_FETCHED null", len(F))
P
fi
stop; judge_hb crescendo_p59ll_null crescendo_p59ll_fix; judge_wg --all crescendo_bh3_p59ll_null crescendo_bh3_p59ll_fix
$PY $O/live/report_code.py attack; $PY $O/live/report_code.py bh; echo "P59LIVE_RC $?"
