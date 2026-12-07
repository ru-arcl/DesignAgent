#!/usr/bin/env bash
# ============================================================================
#  REPRODUCTION R3: Claude Opus 4.8 x FlatTerrainTask -> reward 6.1183
#  (the best Flat cell in the paper)
# ============================================================================
# Two modes:
#
#   REPLAY=1 (default, NO API KEY, NO NETWORK, NO GPU)
#     Seeds the LLM response cache with the 40 recorded completions in
#     expected/opus_flat/llm_cache/. Every LLM request is then answered from the
#     cache, so the exact search trajectory is replayed and the run reproduces
#     best_score = 6.118285643424732. Only the CPU MPC evaluator runs
#     (734 charged evaluations).
#
#   REPLAY=0 (needs a PAID Anthropic API key)
#     Queries the live API. Costs real money and, at sampling temperature 0.5,
#     will not follow the identical trajectory.
#       LLM_API_KEY_FILE=$HOME/.llm_api_key REPLAY=0 bash reproduce_opus_flat.sh
#
# NOTE ON DROP_PARAMS: Claude Opus 4.8 deprecates the `temperature` field, so the
# paper's run sent the request WITHOUT it (LLM_DROP_PARAMS=temperature). The LLM
# cache is keyed on a hash of the full request body, so this MUST be set for the
# cached responses to be found. The script sets it for you.
set -euo pipefail

ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export DESIGNBENCH_ROOT="$ROOT"
WORK="${WORK:-$ROOT/work}"
RUN=agentx_opus_b2000_s2
REPLAY="${REPLAY:-1}"
MPCPROCS="${MPCPROCS:-8}"
URL="${URL:-https://api.anthropic.com/v1}"

mkdir -p "$WORK/runs"
CACHE="$WORK/cache_${RUN}"; mkdir -p "$CACHE"

if [ "$REPLAY" = "1" ]; then
  cp -n "$ROOT"/expected/opus_flat/llm_cache/*.txt "$CACHE"/ 2>/dev/null || true
  echo ">>> offline replay: seeded $(ls "$CACHE" | wc -l) cached LLM completions into $CACHE"
  export LLM_API_KEY="REPLAY_ONLY_NO_KEY_NEEDED"
else
  KEYFILE="${LLM_API_KEY_FILE:?REPLAY=0 needs LLM_API_KEY_FILE=<file holding your Anthropic key>}"
  LLM_API_KEY="$(cat "$KEYFILE")"; export LLM_API_KEY
fi

# request-body shape used by the original run -- part of the LLM cache key
export SINGULARITYENV_LLM_DROP_PARAMS=temperature
export APPTAINERENV_LLM_DROP_PARAMS=temperature
export SINGULARITYENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
export APPTAINERENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
: > "$WORK/vf_${RUN}.jsonl"

echo ">>> $(date +%F_%H:%M) START $RUN"
bash "$ROOT/run_design_agent.sh" \
  --task FlatTerrainTask --mode agentx \
  --model claude-opus-4-8 --llm-base-url "$URL" \
  --temperature 0.5 --max-tokens 8192 \
  --no-noise --opt-seed 0 --mpc-procs "$MPCPROCS" \
  --max-rule-seq-len 25 --budget 2000 --iterations 40 --ls-rounds 5 --neighbors 6 \
  --output-root "$WORK/runs" --run-name "$RUN" \
  --explore-seed 2 --llm-seed 2 --llm-cache "$CACHE" \
  2>&1 | tee "$WORK/${RUN}.log"

echo
echo "=============================== VERIFY ==============================="
python3 "$ROOT/expected/verify.py" --expected "$ROOT/expected/opus_flat/result.json" \
                                   --run "$WORK/runs/$RUN"
echo
echo "--- was the champion already found inside the paper's 500-evaluation budget? ---"
python3 "$ROOT/expected/champion_budget_check.py" --run "$WORK/runs/$RUN"
