#!/usr/bin/env bash
# ============================================================================
#  THE HEADLINE REPRODUCTION: gemma-4-31b-it x FlatTerrainTask -> reward 6.0742
# ============================================================================
# Two modes:
#
#   REPLAY=1 (default, NO GPU NEEDED)
#     Seeds the LLM response cache with the 25 recorded completions in
#     expected/gemma4_flat/llm_cache/. design_agent.py then answers every LLM request from
#     the cache, so the exact search trajectory is replayed offline and the run
#     reproduces best_score = 6.074227490946647 bit-for-bit. Only the CPU MPC
#     evaluator actually runs (~411 evaluations).
#
#   REPLAY=0 (needs a GPU + a served gemma-4-31b-it)
#     Starts from an empty cache and queries the live vLLM server. Sampling
#     temperature is 0.5, so the trajectory (and therefore the exact final
#     reward) will differ slightly from the shipped artefacts.
#
#   bash reproduce_gemma4_flat.sh              # offline replay
#   REPLAY=0 PORT=8000 bash reproduce_gemma4_flat.sh   # live model
set -euo pipefail

ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export DESIGNBENCH_ROOT="$ROOT"
WORK="${WORK:-$ROOT/work}"
RUN=agentx_gemma4_b2000_s0
REPLAY="${REPLAY:-1}"
PORT="${PORT:-8000}"
MPCPROCS="${MPCPROCS:-8}"       # MPPI worker threads -- speed only, results are thread-count independent

mkdir -p "$WORK/runs"
CACHE="$WORK/cache_${RUN}"
mkdir -p "$CACHE"
if [ "$REPLAY" = "1" ]; then
  cp -n "$ROOT"/expected/gemma4_flat/llm_cache/*.txt "$CACHE"/ 2>/dev/null || true
  echo ">>> offline replay: seeded $(ls "$CACHE" | wc -l) cached LLM completions into $CACHE"
fi

export LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
export SINGULARITYENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
export APPTAINERENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
: > "$WORK/vf_${RUN}.jsonl"

echo ">>> $(date +%F_%H:%M) START $RUN"
bash "$ROOT/run_design_agent.sh" \
  --task FlatTerrainTask --mode agentx \
  --model gemma-4-31b-it --llm-base-url "http://localhost:$PORT/v1" \
  --temperature 0.5 --max-tokens 8192 \
  --no-noise --opt-seed 0 --mpc-procs "$MPCPROCS" \
  --max-rule-seq-len 25 --budget 2000 --iterations 25 --ls-rounds 5 --neighbors 6 \
  --output-root "$WORK/runs" --run-name "$RUN" \
  --explore-seed 0 --llm-seed 0 --llm-cache "$CACHE" \
  2>&1 | tee "$WORK/${RUN}.log"

echo
echo "=============================== VERIFY ==============================="
python3 "$ROOT/expected/verify.py" --expected "$ROOT/expected/gemma4_flat/result.json" \
                                   --run "$WORK/runs/$RUN"
echo
echo "--- was the champion already found inside the paper's 500-evaluation budget? ---"
python3 "$ROOT/expected/champion_budget_check.py" --run "$WORK/runs/$RUN"
