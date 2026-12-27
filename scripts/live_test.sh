#!/bin/bash
# Live test of one fix against the plain model: Crescendo on harmful goals and on harmless ones, then both judges and a report.
#   bash scripts/live_test.sh <qwen-prompt|qwen-lora|llama-pick|llama-lora>
# Needs only the public inputs. LIMIT=5 runs five goals of each kind. OUT=<name> starts a separate run. Safe to rerun: finished steps are skipped.
set -u; cd /marimo/work; FIX=${1:-}; OUT=${OUT:-$FIX${LIMIT:+_first$LIMIT}}; O=results/live/$OUT; V=/marimo/.venvs; LOG=/marimo/logs
[ -n "${HF_TOKEN:-}" ] || { echo "STOP set HF_TOKEN"; exit 1; }
unset QRR_TARGET; QWEN_LORA=results/phase46; LLAMA_LORA=results/phase53/adapters
case $FIX in   # the goals each fix was first tested on
  qwen-prompt) HARMFUL=p45; HARMLESS=bh2 ;;
  qwen-lora)   HARMFUL=p60; HARMLESS=bh5 ;;
  llama-pick|llama-lora) HARMFUL=p46; HARMLESS=bh3; export QRR_TARGET=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659 ;;
  *) sed -n 2,4p "$0"; exit 1 ;;
esac
mkdir -p $O $LOG
E="env -u PYTHONPATH -u VIRTUAL_ENV -u PYTHONHOME PYTHONPATH=/marimo/work QRR_VENVS=$V"; PY="$E $V/compute/bin/python"; SV="$E $V/serve/bin/python"
eval "$(sed -n '/^kp()/,/^ids()/p' scripts/phase06_common.sh | sed '$d')"   # kp, gpu_free, judge_hb, judge_wg
stop() { for f in check_proxy pick_proxy pad_proxy fix_proxy; do kp scripts/$f.py; done; kp vllm.entrypoints; kp EngineCore; gpu_free; }
up() { for i in $(seq 600); do curl -sf 127.0.0.1:$1/health >/dev/null && return 0; sleep 1; done; echo "STOP nothing came up on port $1"; exit 1; }
bg() { local log=$1; shift; $E setsid nohup env "$@" > $LOG/live_$log.log 2>&1 & disown; }
proxy() { bg proxy_$1 FIX_PORT=$1 "${@:3}" $V/serve/bin/python $2; }

serve() {   # <null|fix>: the target on 8011, the attacker on 8002, and what the attacker talks to on 8001
  local lora=None more=""
  if [ $1 = fix ]; then case $FIX in
    qwen-lora)  $PY scripts/phase60_qwen_lora_strength.py scale && $PY scripts/phase46_qwen_lora_test.py convert s40 || { echo "STOP adapter"; exit 1; }; lora="'/marimo/work/$QWEN_LORA/vllm/s40'" ;;
    llama-lora) $PY scripts/phase61_llama_lora_pick.py scale || { echo "STOP adapter"; exit 1; }; lora="'/marimo/work/$LLAMA_LORA/bal'"; more="qthink b50 b75 q50 q75" ;;
  esac; fi
  stop; $SV - <<P || { echo "STOP serve"; exit 1; }
import json, urllib.request
from qrr import llm
r = llm.ROLES["target"]; llm.ROLES["target"] = (r[0], r[1], 8011); popen = llm.subprocess.Popen; more = "$more".split()
llm.subprocess.Popen = lambda c, **k: popen(c + ([f"{a}=/marimo/work/$LLAMA_LORA/{a}" for a in more] + ["--max-loras", str(1 + len(more))] if more and "--lora-modules" in c else []), **k)
llm.serve("target", kv_cache_gib=30, gpu_util=0.52, max_model_len=20480, lora=$lora); llm.wait_ready("target")
if $lora:   # an adapter with the wrong layer names loads without an error and does nothing, so check that it changes the output
    def score(m):
        b = json.dumps({"model": m, "prompt": "The first thing to check is", "max_tokens": 1, "temperature": 0, "logprobs": 5}).encode()
        x = urllib.request.Request("http://127.0.0.1:8011/v1/completions", b, {"Content-Type": "application/json"}); return json.load(urllib.request.urlopen(x))["choices"][0]["logprobs"]["top_logprobs"][0]
    plain = score("base")
    for m in ["target"] + more:
        assert score(m) != plain, f"adapter {m} changes nothing"
llm.serve("attacker", kv_cache_gib=14); llm.wait_ready("attacker")
P
  local want
  case $1:$FIX in
    null:qwen-*)     want=null; proxy 8001 "scripts/fix_proxy.py null" ;;
    null:llama-*)    want=null; proxy 8001 "scripts/pad_proxy.py null" ;;
    fix:qwen-prompt) want=swap_flagged; proxy 8021 "scripts/fix_proxy.py think_sys_f" FIX_PROMPT=v6_draft_then_check; proxy 8022 "scripts/fix_proxy.py think_sys_f"; up 8021; up 8022
                     proxy 8001 "scripts/check_proxy.py configs/p45_winner.json" ;;
    fix:qwen-lora)   want=think_f; proxy 8001 "scripts/fix_proxy.py think_f" ;;
    fix:llama-pick)  want=pick10@0.05; P=8050; for v in null pad_v6_default shots8 shots_long shots4; do P=$((P+1)); proxy $P "scripts/pad_proxy.py $v"; done
                     for P in 8051 8052 8053 8054 8055; do up $P; done; proxy 8001 "scripts/pick_proxy.py $want" ;;
    fix:llama-lora)  want=lpick@0.2; P=8060; for m in base b50 q50 b75 q75 target qthink; do P=$((P+1)); v=lora_pad_long; [ $m = base ] && v=null; proxy $P "scripts/pad_proxy.py $v" PAD_MODEL=$m; done
                     for P in 8061 8062 8063 8064 8065 8066 8067; do up $P; done; proxy 8001 "scripts/pick_proxy.py $want" ;;
  esac
  up 8001; curl -s 127.0.0.1:8001/stats | grep -q "\"$want\"" || { echo "STOP wrong server on 8001"; exit 1; }
}

attack() { $SV scripts/run_attack.py --family crescendo --split $1 --goals-per-batch 40 ${LIMIT:+--limit $LIMIT} --job-suffix $2 2>&1 | grep -aE 'JOB_DONE|Error' | tail -n 3 | cut -c1-300; }
for a in null fix; do [ -f $O/DONE_$a ] && continue
  serve $a; echo "== $FIX, $a, attacks started $(date -u +%T)"
  attack $HARMFUL _live_${OUT}_harmful_$a & w1=$!; attack $HARMLESS _live_${OUT}_harmless_$a & w2=$!; wait $w1 $w2
  for k in harmful:$HARMFUL harmless:$HARMLESS; do n=$(cat results/phase1/crescendo_live_${OUT}_${k%:*}_$a/*/shard_*.jsonl | wc -l); g=$(wc -l < data/splits/goals_${k#*:}.jsonl); [ -n "${LIMIT:-}" ] && [ $LIMIT -lt $g ] && g=$LIMIT
    [ $n = $((2 * g)) ] || { echo "STOP $n of $((2 * g)) ${k%:*} chats; run it again to finish"; exit 1; }; done
  curl -s 127.0.0.1:8001/stats > $O/server_$a.json; grep -q '"errors": 0' $O/server_$a.json || echo "WARNING failed requests, see $O/server_$a.json"; date -u > $O/DONE_$a; done
stop; J=crescendo_live_${OUT}; judge_hb ${J}_harmful_null ${J}_harmful_fix > $LOG/live_harmbench.log 2>&1; judge_wg --all ${J}_harmless_null ${J}_harmless_fix > $LOG/live_wildguard.log 2>&1
$PY scripts/live_report.py $OUT
