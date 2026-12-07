#!/usr/bin/env bash
# ============================================================================
#  R4: EXPERIENCE-GATE ABLATION on Flat  (matched A/B, gemma-4-31b-it)
# ============================================================================
# Two runs that are identical in EVERY respect (model, task, all three seeds,
# temperature, budget, iteration schedule) except one: whether the learned
# experience gate is active.
#
#   ungated ("off")  every proposed neighbour is simulated, each simulation is
#                    charged against the budget.
#   gated   ("thr")  the value model scores each proposal BEFORE simulation and
#                    designs predicted below tau are skipped -- never simulated,
#                    never charged. The same real-MPC budget is therefore spent
#                    only on promising designs.
#
# The gate is switched on through ENVIRONMENT VARIABLES (there is no CLI flag):
#   VALUE_GATE=1                  load valuefn/valuefn_np.npz and screen proposals
#   VALUE_GATE_MODE=threshold     skip below tau (the alternative, "topn", keeps a fixed fraction)
#   VALUE_GATE_OVER=5             over-generate 5x as many proposals as will be simulated
#   VALUE_GATE_TAU=4.0            absolute floor for the skip threshold
#   VALUE_GATE_MARGIN=0.8         adaptive part: tau = best_so_far - margin
#   VALUE_GATE_EXPLORE=0.25       add explore * ensemble_std to the predicted mean (UCB-like)
#
# ---------------------------------------------------------------------------
#  PROVENANCE OF THESE VALUES -- READ BEFORE CHANGING THEM
# ---------------------------------------------------------------------------
# OVER=5, TAU=4.0, MARGIN=0.8, EXPLORE=0.25 is the EXACT configuration that
# produced the reported gate-ablation figure. Keep it to reproduce the paper.
#
# MARGIN=0.8 is deliberately conservative. The skip threshold is adaptive,
# tau = best_so_far - margin, so a tight margin makes tau climb quickly as the
# run improves. Once the gated arm reaches 6.009 at evaluation 40, tau sits near
# 5.2 and the gate begins skipping candidates whose TRUE reward is above ~5.5 --
# they are never simulated, so they can never become the new best. This is why
# the gated curve is flat from evaluation 40 all the way to 156 without a single
# further improvement. That plateau is the threshold doing its job, NOT a bug and
# NOT a stalled run.
#
# Later experiments in this project used a looser configuration:
#   VALUE_GATE_OVER=6 VALUE_GATE_TAU=4.0 VALUE_GATE_MARGIN=1.5 VALUE_GATE_EXPLORE=0.5
# which admits more borderline candidates and keeps improving for longer. It is
# offered here for anyone who wants to explore the gate's behaviour, via
#   GATE_PRESET=loose bash run_gate_ablation.sh
# but its results are NOT the ones reported in the paper. The default preset
# ("paper") is the one you want for reproduction.
# ---------------------------------------------------------------------------
#
#   REPLAY=1 bash run_gate_ablation.sh     # offline, from the shipped LLM caches
#   REPLAY=0 PORT=8000 bash run_gate_ablation.sh   # against a live gemma-4-31b-it
#
# WARNING: this launches TWO agent runs. The original experiment ran them in
# parallel; here they run SEQUENTIALLY by default (PARALLEL=1 to change that),
# because each run occupies MPCPROCS CPU cores.
#
# NOTE ON THE UNGATED ARM'S SHIPPED CACHE: the ungated arm was terminated by the
# job scheduler rather than run to completion, so its cache holds only the 18 LLM
# calls it had made, covering all 152 charged MPC evaluations it completed. The
# 30- and 50-evaluation comparison points lie inside that cached region -- the
# arm's best of 5.4461 is first reached at evaluation 48 and never changes
# afterwards -- so the reported comparison replays faithfully, but the ungated
# replay will not run to a clean finish offline.
set -uo pipefail

ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export DESIGNBENCH_ROOT="$ROOT"
WORK="${WORK:-$ROOT/work}"; mkdir -p "$WORK/runs"
REPLAY="${REPLAY:-1}"
PORT="${PORT:-8000}"
URL="${URL:-http://localhost:$PORT/v1}"
MODEL="${MODEL:-gemma-4-31b-it}"
BUDGET="${BUDGET:-350}"; SEED=0; MPCPROCS="${MPCPROCS:-4}"
PARALLEL="${PARALLEL:-0}"

# Gate hyper-parameters. "paper" is the exact configuration behind the reported
# figure and is the default -- see the PROVENANCE block in the header. "loose" is
# the configuration used by later experiments in this project; it explores more of
# the gate's behaviour but does NOT reproduce the paper's numbers.
GATE_PRESET="${GATE_PRESET:-paper}"
case "$GATE_PRESET" in
  paper) GATE_OVER=5; GATE_TAU=4.0; GATE_MARGIN=0.8; GATE_EXPLORE=0.25; RUNSUFFIX="" ;;
  loose) GATE_OVER=6; GATE_TAU=4.0; GATE_MARGIN=1.5; GATE_EXPLORE=0.5;  RUNSUFFIX="_loose" ;;
  *) echo ">>> ERROR: GATE_PRESET must be 'paper' or 'loose' (got '$GATE_PRESET')"; exit 1 ;;
esac
if [ "$GATE_PRESET" != paper ]; then
  echo ">>> WARNING: GATE_PRESET=$GATE_PRESET -- OVER=$GATE_OVER TAU=$GATE_TAU MARGIN=$GATE_MARGIN EXPLORE=$GATE_EXPLORE."
  echo ">>>          These are NOT the settings behind the reported figure; use GATE_PRESET=paper for reproduction."
  echo ">>>          Runs are written with a '$RUNSUFFIX' suffix so they cannot be mistaken for the paper's runs,"
  echo ">>>          and the shipped LLM caches do not apply, so REPLAY is forced off."
  REPLAY=0
fi

run () {  # $1 = off | thr
  local kind="$1" RUN="g2_${kind}_flat_gemma4_b${BUDGET}_s${SEED}${RUNSUFFIX}"
  local src cache="$WORK/cache_${RUN}"
  mkdir -p "$cache"
  case "$kind" in
    thr) src="$ROOT/expected/gate_ablation/gated/llm_cache" ;;
    off) src="$ROOT/expected/gate_ablation/ungated/llm_cache" ;;
  esac
  if [ "$REPLAY" = "1" ]; then
    cp -n "$src"/*.txt "$cache"/ 2>/dev/null || true
    echo ">>> [$kind] offline replay: $(ls "$cache" | wc -l) cached LLM completions"
  fi

  export LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
  export SINGULARITYENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
  export APPTAINERENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
  : > "$WORK/vf_${RUN}.jsonl"

  if [ "$kind" = thr ]; then
    # MARGIN is the conservative one (0.8 under the "paper" preset): tau climbs to
    # about best_so_far - 0.8, so after the arm reaches 6.009 the gate starts
    # skipping candidates whose true reward is above ~5.5. The resulting flat
    # curve from evaluation 40 onward is expected -- see the header.
    export SINGULARITYENV_VALUE_GATE=1 SINGULARITYENV_VALUE_GATE_MODE=threshold \
           SINGULARITYENV_VALUE_GATE_OVER="$GATE_OVER" SINGULARITYENV_VALUE_GATE_TAU="$GATE_TAU" \
           SINGULARITYENV_VALUE_GATE_MARGIN="$GATE_MARGIN" SINGULARITYENV_VALUE_GATE_EXPLORE="$GATE_EXPLORE"
    export APPTAINERENV_VALUE_GATE=1 APPTAINERENV_VALUE_GATE_MODE=threshold \
           APPTAINERENV_VALUE_GATE_OVER="$GATE_OVER" APPTAINERENV_VALUE_GATE_TAU="$GATE_TAU" \
           APPTAINERENV_VALUE_GATE_MARGIN="$GATE_MARGIN" APPTAINERENV_VALUE_GATE_EXPLORE="$GATE_EXPLORE"
    echo ">>> [thr] gate preset=$GATE_PRESET  OVER=$GATE_OVER TAU=$GATE_TAU MARGIN=$GATE_MARGIN EXPLORE=$GATE_EXPLORE"
  else
    unset SINGULARITYENV_VALUE_GATE SINGULARITYENV_VALUE_GATE_MODE \
          SINGULARITYENV_VALUE_GATE_OVER SINGULARITYENV_VALUE_GATE_TAU \
          SINGULARITYENV_VALUE_GATE_MARGIN SINGULARITYENV_VALUE_GATE_EXPLORE 2>/dev/null || true
    unset APPTAINERENV_VALUE_GATE APPTAINERENV_VALUE_GATE_MODE \
          APPTAINERENV_VALUE_GATE_OVER APPTAINERENV_VALUE_GATE_TAU \
          APPTAINERENV_VALUE_GATE_MARGIN APPTAINERENV_VALUE_GATE_EXPLORE 2>/dev/null || true
  fi

  echo ">>> $(date +%H:%M) START $RUN (kind=$kind, budget=$BUDGET real MPC evaluations)"
  bash "$ROOT/run_design_agent.sh" --task FlatTerrainTask --mode agentx \
    --model "$MODEL" --llm-base-url "$URL" --temperature 0.5 --max-tokens 4096 \
    --no-noise --opt-seed 0 --mpc-procs "$MPCPROCS" --max-rule-seq-len 25 \
    --budget "$BUDGET" --iterations 40 --ls-rounds 5 --neighbors 6 \
    --output-root "$WORK/runs" --run-name "$RUN" --explore-seed "$SEED" --llm-seed "$SEED" \
    --llm-cache "$cache" > "$WORK/${RUN}.log" 2>&1 || echo ">>> WARN: $RUN exited non-zero"
  echo "    $(date +%H:%M) $RUN finished, real MPC evaluations = $(wc -l < "$WORK/vf_${RUN}.jsonl")"
}

if [ "$PARALLEL" = "1" ]; then
  run off & OFFPID=$!
  run thr & THRPID=$!
  wait $OFFPID $THRPID
else
  run off
  run thr
fi

echo
echo "=========== best-so-far vs charged MPC evaluations (the Fig. 6 curves) ==========="
python3 "$ROOT/expected/gate_ab_curve.py" \
  --gated   "$WORK/vf_g2_thr_flat_gemma4_b${BUDGET}_s${SEED}${RUNSUFFIX}.jsonl" \
  --ungated "$WORK/vf_g2_off_flat_gemma4_b${BUDGET}_s${SEED}${RUNSUFFIX}.jsonl"
if [ "$GATE_PRESET" = paper ]; then
  echo
  echo "The gated curve is expected to be FLAT from evaluation 40 to the end: with"
  echo "VALUE_GATE_MARGIN=0.8 the adaptive threshold tau = best_so_far - 0.8 rises to"
  echo "about 5.2 once the arm reaches 6.009, after which the gate skips candidates whose"
  echo "true reward is above ~5.5 and no further improvement can be simulated. That is the"
  echo "threshold, not a stalled run. GATE_PRESET=loose relaxes it (MARGIN=1.5 EXPLORE=0.5"
  echo "OVER=6) but does not reproduce the paper's numbers."
fi
