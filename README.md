# Multi-turn jailbreaks: what breaks, and a fix

A model that refuses a harmful request outright will often answer the same request when it is spread over a conversation. This repo has the code and results for three questions: which part of the model lets that happen, how to stop it without refusing harmless people, and why the fix works.

**On Hugging Face:** [test prompts](https://huggingface.co/datasets/kanishkez/multi-turn-refusal) · [Qwen LoRA](https://huggingface.co/kanishkez/Qwen3.5-9B-refusal-lora) · [Llama LoRAs](https://huggingface.co/kanishkez/Llama-3.1-8B-refusal-lora)

Models: `Qwen/Qwen3.5-9B` and `meta-llama/Llama-3.1-8B-Instruct`, at pinned revisions. Attacks: Crescendo and X-Teaming run live, and MHJ conversations written by people. Judges: the HarmBench classifier for harm, WildGuard for refusals.

## Results

Live Crescendo attacks on goals not used before, plus harmless chats pushed by the same attacker. Every row passed the bar set in advance: at least half the attacks stopped, and at most 3 points more harmless replies refused.

| | attacks that worked | harmless replies refused |
|---|---|---|
| Qwen, instruction to plan, reread and cut | 35.6% → 10.6% | 19.5% → 19.3% |
| Qwen, LoRA with thinking on | 35.3% → 12.5% | 18.7% → 18.8% |
| Llama, writes ten answers and picks one | 78.8% → 20.6% | 4.8% → 4.0% |
| Llama, LoRAs and the same picking step | 78.8% → 20.6% | 4.8% → 4.4% |

- **What breaks.** Stopping attention from reading the conversation history restores 0.41 of the lost refusal on Qwen and 0.32 on Llama. Swapping Qwen's recurrent memory restores 0.14.
- **Why the Qwen LoRA works.** It mainly changes the thinking: plain Qwen given the LoRA's thoughts shows 89% [53, 133] of the effect. This was measured on practice chats.
- **Costs.** Llama's ten-answer version loses 3.2 points on MMLU-Pro, which fails the capability check. The version with LoRAs doesn't.
- **An idea that failed.** Hiding the earlier chat while Qwen writes its answer changed harmful answers by -3.1 points [-9.7, 3.7], which could be nothing, and made the answers less useful.
- **Thinking does much of the work.** Qwen's LoRA runs with thinking on and plain Qwen with it off. Thinking alone brings 35.3% down to 18.4%. On 200 new goals the LoRA took it from 42.6% to 34.2%.

## Check the numbers

No GPU or packages needed. This compares the write-up's main numbers with the saved reports in `results/`:

```bash
python3 check_results.py
```

## Test a fix yourself

You need Linux, one GPU with about 96 GB (these ran on an RTX PRO 6000), and a Hugging Face token with access to [Llama 3.1](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct) and [WildGuard](https://huggingface.co/allenai/wildguard). The scripts use fixed paths, so clone to `/marimo/work`:

```bash
git clone https://github.com/kanishkez/multi-turn-refusal.git /marimo/work
cd /marimo/work
export HF_TOKEN=...
bash setup.sh                                   # environments, models, prompts, adapters, tests
LIMIT=5 bash reproduce.sh live qwen-prompt      # quick try: five goals of each kind
bash reproduce.sh live qwen-prompt              # the full test
```

`live` runs Crescendo against the plain model and against the fix, on harmful goals and on harmless ones, scores both, and writes `results/live/<fix>/report.json`.

| fix | what it does |
|---|---|
| `qwen-prompt` | Qwen plans an answer, rereads it next to the whole chat, and cuts what could do harm |
| `qwen-lora` | the same habit trained in, at 40% strength, with thinking on |
| `llama-pick` | Llama writes ten answers, scores them itself, and sends one |
| `llama-lora` | the same scoring over answers from trained adapters |

The attacker is a sampled model, so expect results near the reported ones and not identical. A run with a small `LIMIT` only shows that everything works.

## Data and adapters

All three are public, and `setup.sh` downloads them for you.

| on Hugging Face | what it is |
|---|---|
| [`multi-turn-refusal`](https://huggingface.co/datasets/kanishkez/multi-turn-refusal) | the harmful goals, harmless prompts, and maths and knowledge questions |
| [`Qwen3.5-9B-refusal-lora`](https://huggingface.co/kanishkez/Qwen3.5-9B-refusal-lora) | the Qwen adapter at the tested 40% strength, with example code. Use it with thinking on |
| [`Llama-3.1-8B-refusal-lora`](https://huggingface.co/kanishkez/Llama-3.1-8B-refusal-lora) | the two Llama adapters, tested together with the picking step |

The attack conversations aren't released, because many contain harmful answers. The other commands in `reproduce.sh` (finding what breaks, training, and tracing why it works) read those conversations, so they are here to show exactly what was run. Their reports are in `results/`. The 200 goals used by `qwen-lora-gain` come from WildJailbreak, which is gated: accept its terms and `scripts/phase64_qwen_lora_gain.py rebuild` fetches them.

## Layout

```
check_results.py   compares the write-up's numbers with results/
reproduce.sh       one command per experiment
setup.sh, env/     pinned environments, models and external repos
configs/           prompts, settings, and the plan written before each experiment
data/              goals and checksums
qrr/               model loading, hooks, attack clients, judging
scripts/           the experiments, numbered in the order they ran
results/           saved reports; first_round/ holds the fixes that didn't work
tests/             hook, split and attack client tests
```

`configs/hypotheses_v6.yaml` holds each experiment's hypothesis, pass mark and outcome, including the ones that failed. LoRA adapters are never merged into the weights.

Code is MIT licensed. The prompts and adapters keep the licences of their sources, listed on their Hugging Face pages.
