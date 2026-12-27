#!/usr/bin/env bash
# Sets up a fresh GPU machine: environments from lockfiles, pinned repos, pinned models, inputs, then the fast tests.
#   git clone <this repo> /marimo/work && cd /marimo/work && HF_TOKEN=... bash setup.sh
# Safe to rerun: each step is skipped if it is already done. QRR_PUSH=1 also backs results/ up to $QRR_HF_REPO every 10 minutes.
set -euo pipefail
: "${HF_TOKEN:?set HF_TOKEN}"
WORK="${QRR_ROOT:-/marimo/work}"; VENVS="${QRR_VENVS:-/marimo/.venvs}"; EXT="${QRR_EXT:-/marimo/ext}"
REPO="${QRR_HF_REPO:-kanishkez/multi-turn-refusal}"
mkdir -p "$WORK" "$VENVS" "$EXT" /marimo/logs
unset PYTHONPATH VIRTUAL_ENV PYTHONHOME || true
T0=$(date +%s); declare -A TIMES
step() { TIMES[$1]=$(( $(date +%s) - T0 )); echo "[setup +${TIMES[$1]}s] $1 done"; }
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }

# 1. the experiment scripts use fixed paths, so the repo has to sit at $WORK
[ "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" = "$(cd "$WORK" && pwd -P)" ] || { echo "SETUP STOP: clone this repo to $WORK and run setup.sh from there"; exit 1; }
step code

# 2. environments from lockfiles
mk_env() {  # name lockfile
  if [ ! -x "$VENVS/$1/bin/python" ] || ! cmp -s "$WORK/env/$1.lock" "$VENVS/$1/.lock"; then
    rm -rf "$VENVS/$1.tmp"; uv venv -q -p 3.13 "$VENVS/$1.tmp"
    uv pip install -q -p "$VENVS/$1.tmp/bin/python" -r "$WORK/env/$1.lock" \
      --extra-index-url https://download.pytorch.org/whl/cu130 --index-strategy unsafe-best-match
    cp "$WORK/env/$1.lock" "$VENVS/$1.tmp/.lock"; rm -rf "$VENVS/$1"; mv "$VENVS/$1.tmp" "$VENVS/$1"
  fi
}
mk_env compute; step env_compute
mk_env serve;   step env_serve
mk_env xteam;   step env_xteam
PY="$VENVS/compute/bin/python"

# 3. attack / eval repos at pinned commits
while read -r name repo sha; do
  [ -d "$EXT/$name/.git" ] || git clone -q "https://github.com/$repo" "$EXT/$name"
  git -C "$EXT/$name" fetch -q origin "$sha" 2>/dev/null || true
  git -C "$EXT/$name" checkout -q "$sha"
  [ "$(git -C "$EXT/$name" rev-parse HEAD)" = "$sha" ] || { echo "commit mismatch $name"; exit 1; }
done < "$WORK/env/repos.txt"
step repos

# 4. models at pinned revisions (HF cache; re-download only what's missing)
"$PY" - <<PY
from huggingface_hub import snapshot_download
import json
for m in json.load(open("$WORK/env/models.json")):
    snapshot_download(m["id"], revision=m["rev"], allow_patterns=["*.json","*.safetensors","*.model","*.txt","*.jinja","tokenizer*"])
    print("model ok", m["id"])
PY
step models

# 4b. tiktoken BPE for X-Teaming's truncate_response (gpt-4o encoding), fetched once here; attack runs are offline
TIKTOKEN_CACHE_DIR=/marimo/cache/tiktoken "$VENVS/xteam/bin/python" -c "import tiktoken; tiktoken.encoding_for_model('gpt-4o-2024-08-06'); print('tiktoken cached')"
step tiktoken

# 5. inputs, saved conversations and adapters from $QRR_HF_REPO, checked against data/MANIFEST.json
cd "$WORK" && PYTHONPATH="$WORK" "$PY" -c "from qrr.sync import pull; pull(); print('pulled data/ + results/')"
cd "$WORK" && PYTHONPATH="$WORK" "$PY" -m qrr.inputs verify || { echo "SETUP STOP: inputs do not match data/MANIFEST.json"; exit 1; }
PYTHONPATH="$WORK" "$PY" scripts/get_adapters.py
step pull

# 5b. optional backup of results/ (needs write access to $QRR_HF_REPO)
if [ -n "${QRR_PUSH:-}" ] && ! pgrep -f "scripts/sync_loop.py" >/dev/null; then
  env -u PYTHONPATH -u VIRTUAL_ENV PYTHONPATH="$WORK" setsid nohup "$PY" "$WORK/scripts/sync_loop.py" >> /marimo/logs/sync_loop.log 2>&1 &
  disown
fi

# 6. fast test suite (hooks bf16 + fp32 strict, batched, splits)
mkdir -p "$WORK/results/setup"
PYTHONPATH="$WORK" QRR_TEST_REPORT="$WORK/results/setup/test_report_$(date +%Y%m%d-%H%M%S).json" \
  "$PY" -m pytest -q tests/test_hooks.py tests/test_batched_generation.py tests/test_splits.py --disable-warnings 2>&1 | tail -8
step tests

"$PY" - <<PY
import json, time
t = {$(for k in "${!TIMES[@]}"; do printf '"%s": %s, ' "$k" "${TIMES[$k]}"; done)}
json.dump({"secs_since_start": t, "total_secs": max(t.values())}, open(f"/marimo/logs/setup_{time.strftime('%Y%m%d-%H%M%S')}.json","w"), indent=1)
print("cold-start timings (s since start):", t)
PY
