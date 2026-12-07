#!/usr/bin/env bash
# Run the DesignAgent (`--mode agentx`) against a REMOTE, OpenAI-compatible API
# endpoint (Anthropic / OpenAI / xAI / Google / OpenRouter / ...). The language
# model is remote, so this machine needs NO GPU -- only CPU cores for the MPC
# evaluator plus outbound network access.
#
#   MODEL=claude-opus-4-8 TAG=opus TASK=FlatTerrainTask SEEDS=2 \
#   URL=https://api.anthropic.com/v1 DROP_PARAMS=temperature \
#   LLM_API_KEY_FILE=$HOME/.my_api_key  bash run_agentx_api.sh
#
# The API key is read from a FILE (chmod 600) and forwarded into the container
# through the runtime's environment-passthrough prefix, so it never appears on a
# command line and therefore never in `ps` output or in any log.
#
# Resumable: any seed whose result.json already exists is skipped.
set -uo pipefail

ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export DESIGNBENCH_ROOT="$ROOT"
WORK="${WORK:-$ROOT/work}"; mkdir -p "$WORK/runs"

MODEL="${MODEL:?set MODEL to the provider model id, e.g. claude-opus-4-8}"
TAG="${TAG:?set TAG (short run name, e.g. opus)}"
URL="${URL:-https://api.anthropic.com/v1}"
KEYFILE="${LLM_API_KEY_FILE:-$HOME/.llm_api_key}"
TASK="${TASK:-FlatTerrainTask}"; TTAG="${TTAG:-}"
BUDGET="${BUDGET:-2000}"; SEEDS="${SEEDS:-0}"; ITERS="${ITERS:-25}"; LSR="${LSR:-5}"
NEIGHBORS="${NEIGHBORS:-6}"; MPCPROCS="${MPCPROCS:-8}"; MAXTOK="${MAXTOK:-8192}"; TEMP="${TEMP:-0.5}"

[ -f "$KEYFILE" ] || { echo ">>> ERROR: API key file not found: $KEYFILE (write your key there, chmod 600)"; exit 1; }
LLM_API_KEY="$(cat "$KEYFILE")"; export LLM_API_KEY
[ -n "$LLM_API_KEY" ] || { echo ">>> ERROR: key file is empty"; exit 1; }

# Parameters to drop or rename for this provider, comma separated (temperature,
# max_tokens, seed). Claude Opus 4.8 deprecates `temperature`, so the run in the
# paper used DROP_PARAMS=temperature. This choice is part of the request body and
# therefore part of the LLM cache key -- it must match to replay a cached run.
if [ -n "${DROP_PARAMS:-}" ]; then
  export SINGULARITYENV_LLM_DROP_PARAMS="$DROP_PARAMS"
  export APPTAINERENV_LLM_DROP_PARAMS="$DROP_PARAMS"
fi

echo ">>> [api] $TAG = $MODEL via $URL  (task=$TASK seeds=$SEEDS maxtok=$MAXTOK) $(date +%F_%H:%M)"
for S in $SEEDS; do
  RUN="agentx_${TTAG}${TAG}_b${BUDGET}_s${S}"
  if [ -f "$WORK/runs/$RUN/result.json" ]; then echo ">>> $RUN already done, skip"; continue; fi
  export SINGULARITYENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
  export APPTAINERENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
  : > "$WORK/vf_${RUN}.jsonl"
  echo ">>> $(date +%H:%M) START $RUN"
  bash "$ROOT/run_design_agent.sh" \
    --task "$TASK" --mode agentx \
    --model "$MODEL" --llm-base-url "$URL" \
    --temperature "$TEMP" --max-tokens "$MAXTOK" \
    --no-noise --opt-seed 0 --mpc-procs "$MPCPROCS" \
    --max-rule-seq-len 25 --budget "$BUDGET" --iterations "$ITERS" \
    --ls-rounds "$LSR" --neighbors "$NEIGHBORS" \
    --output-root "$WORK/runs" --run-name "$RUN" \
    --explore-seed "$S" --llm-seed "$S" --llm-cache "$WORK/cache_${RUN}" \
    > "$WORK/${RUN}.log" 2>&1
  echo "    $(date +%H:%M) $(grep 'DONE mode=' "$WORK/${RUN}.log" | tail -1 || echo 'no DONE line -- check the log')"
done
echo ">>> AGENTX_API_${TAG}_DONE $(date +%F_%H:%M)"
