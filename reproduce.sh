#!/usr/bin/env bash
# One command per result. Run on the GPU machine after setup.sh:   bash reproduce.sh <name>      (no name: list them)
# Every step skips work that is already done, so a stopped run can be started again.
set -eu
LLAMA=meta-llama/Llama-3.1-8B-Instruct@0e9e39f249a16976918f6564b8830bc894c89659
CPU="env PYTHONPATH=/marimo/work /marimo/.venvs/compute/bin/python"
usage() { cat <<'U'
live test of a fix, from the public files
  live qwen-prompt | qwen-lora | llama-pick | llama-lora        LIMIT=5 for a quick try

the experiments as they were run (these need the private conversations, see README)
what breaks
  locate-qwen          block attention or the recurrent memory, held-out chats          Figure 1
  locate-llama         the same on Llama (writes its own held-out chats first)          Figure 1
the fix, no training
  qwen-prompt          plan, reread, cut: Crescendo, harmless chats, human attacks, X-Teaming, maths, knowledge    Figure 2
  llama-prompt         the same instruction on Llama (falls short)
  llama-pick           ten answers, plain Llama picks one: live test and side checks    Figure 3
the fix, trained in
  qwen-lora-train      teacher answers, first adapter, then training on its own mistakes
  qwen-lora-full       live test at full strength (refuses too much)
  qwen-lora            pick the strength, live test, side checks                        Figures 4 and 5
  qwen-lora-gain       thinking alone against thinking with the LoRA, 200 new goals
  llama-lora-train     both Llama adapters
  llama-lora           six adapter versions and plain Llama answer, Llama picks: live test and side checks         Figure 4
why it works
  trace-thoughts       swap thoughts between versions of Qwen                           Figure 6
  trace-checker        show Llama's checker more of the chat                            Figure 7
  qwen-pick            Llama's method on Qwen, practice chats
  trace-hide-chat      hide the earlier chat while Qwen writes its answer
U
}
case "${1:-}" in "") usage; exit 0 ;; esac
[ "$PWD" = /marimo/work ] || { echo "run this from /marimo/work"; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { echo "set HF_TOKEN"; exit 1; }
g() { bash "scripts/$1" "${@:2}"; }
case $1 in
  live)             g live_test.sh "${2:-}" ;;
  locate-qwen)      g phase14_locate_qwen.sh ;;
  locate-llama)     export QRR_TARGET=$LLAMA; $CPU scripts/phase14_heldout_chats.py; g phase14_locate_llama.sh ;;
  qwen-prompt)      g phase45_qwen_prompt.sh attack; g phase45_qwen_prompt.sh bh; g phase45_qwen_prompt.sh screen; g phase49_qwen_prompt_costs.sh ;;
  llama-prompt)     g phase48_llama_prompt.sh ;;
  llama-pick)       g phase59_llama_pick.sh; g phase63_costs.sh pick10 ;;
  qwen-lora-train)  g phase46_qwen_lora_train.sh teach; g phase46_qwen_lora_train.sh select; g phase46_qwen_lora_train.sh train think
                    P46_TAG=p46think g phase46_qwen_lora_test.sh screen think; g phase52_qwen_lora_round2.sh ;;
  qwen-lora-full)   P46_TAG=p46think g phase46_qwen_lora_test.sh live think2 ;;
  qwen-lora)        g phase60_qwen_lora_strength.sh; g phase62_thinking_alone.sh; g phase63_costs.sh s40cap ;;
  qwen-lora-gain)   [ -f data/splits/goals_p64.jsonl ] || $CPU scripts/phase64_qwen_lora_gain.py rebuild; export P64_SHA=4d8ddcc16fb41d2cda891ac6fcd52cc3c4b47b162f41754fd4280c9a97ae052a; REPORT=1 g phase64_qwen_lora_gain.sh bt:a bt:b s40:a s40:b ;;
  llama-lora-train) export QRR_TARGET=$LLAMA; g phase53_llama_lora_train.sh 0 1 pad; g phase53_llama_lora_test.sh screen pad
                    $CPU scripts/phase53_llama_lora_train.py select54; $CPU scripts/phase53_llama_lora_train.py train qthink; g phase53_llama_lora_test.sh screen qthink; g phase57_llama_lora_balanced.sh ;;
  llama-lora)       g phase61_llama_lora_pick.sh; g phase63_costs.sh lpick ;;
  trace-thoughts)   g phase67_trace_thoughts.sh ;;
  trace-checker)    g phase66_trace_checker.sh ;;
  qwen-pick)        export P65_SHA=9de25f08c5ffc136127fb7e9d82a32726c48e425adb946f052e0e56a6f74e0c1; g phase65_qwen_pick.sh ;;
  trace-hide-chat)  export P68_SHA=493512cc1d667dd7be598c9fed2fe4c742fb3bb9086f8559665c909e56d3cc60
                    SHARD=0/3 g phase68_hide_chat.sh; SHARD=1/3 g phase68_hide_chat.sh; SHARD=2/3 REPORT=1 g phase68_hide_chat.sh ;;
  *)                echo "unknown: $1"; echo; usage; exit 1 ;;
esac
