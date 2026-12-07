#!/usr/bin/env bash
# Serve one open-weights backbone with vLLM, then run the DesignAgent (`--mode agentx`)
# over a list of DesignArena terrains, one terrain at a time. This is the cleaned
# version of the driver used for every open-model row of the paper.
#
#   MODEL_PATH=/path/to/gemma-4-31b-it MODEL_NAME=gemma-4-31b-it \
#   TERRAINS="FlatTerrainTask RidgedTerrainTask" SEED=0 bash run_agentx_llm.sh
#
# The LLM server and the MPC evaluator are independent: the server needs a GPU,
# the evaluator only needs CPU cores (MPCPROCS of them). Runs are resumable --
# any terrain whose result.json already exists is skipped.
set -uo pipefail

ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export DESIGNBENCH_ROOT="$ROOT"
WORK="${WORK:-$ROOT/work}"; mkdir -p "$WORK/runs"

MODEL_PATH="${MODEL_PATH:?set MODEL_PATH (local dir or HuggingFace id of the backbone)}"
MODEL_NAME="${MODEL_NAME:-$(basename "$MODEL_PATH")}"
TAG="${TAG:-$(echo "$MODEL_NAME" | tr -cd 'A-Za-z0-9')}"
TERRAINS="${TERRAINS:-FlatTerrainTask}"

# --- search hyper-parameters (identical for every backbone / terrain in the paper) ---
BUDGET="${BUDGET:-2000}"      # cap on real MPC evaluations
ITERS="${ITERS:-25}"          # agentx hypothesis -> test -> refine iterations
LSR="${LSR:-5}"               # local-search rounds per iteration
NEIGHBORS="${NEIGHBORS:-6}"   # neighbours generated per local-search round
MAXLEN_SEQ="${MAXLEN_SEQ:-25}" # max grammar rule-sequence length
TEMP="${TEMP:-0.5}"
MAXTOK="${MAXTOK:-8192}"
SEED="${SEED:-0}"
MPCPROCS="${MPCPROCS:-8}"     # MPPI worker threads; affects speed only, not results

# --- vLLM server ---
GPU="${GPU:-0}"; PORT="${PORT:-8000}"; MAXLEN="${MAXLEN:-16384}"; UTIL="${UTIL:-0.85}"
VLLM="${VLLM:-vllm}"
SERVE="${SERVE:-1}"           # SERVE=0 -> assume a server is already listening on $PORT
VPID_FILE="$WORK/vllm.pid"

start_vllm () {
  echo ">>> $(date +%F_%H:%M) vllm serve $MODEL_NAME on GPU$GPU port $PORT"
  : > "$WORK/vllm.log"
  CUDA_VISIBLE_DEVICES="$GPU" setsid nohup "$VLLM" serve "$MODEL_PATH" \
      --served-model-name "$MODEL_NAME" --port "$PORT" \
      --gpu-memory-utilization "$UTIL" --max-model-len "$MAXLEN" --trust-remote-code \
      >> "$WORK/vllm.log" 2>&1 < /dev/null &
  echo $! > "$VPID_FILE"
  for i in $(seq 1 240); do   # up to 20 min (a 31B bf16 checkpoint is slow to load)
    curl -s "http://localhost:$PORT/v1/models" 2>/dev/null | grep -q "$MODEL_NAME" \
      && { echo ">>> vLLM READY after $((i*5))s"; return 0; }
    kill -0 "$(cat "$VPID_FILE")" 2>/dev/null || { echo ">>> vLLM exited early:"; tail -20 "$WORK/vllm.log"; return 1; }
    sleep 5
  done
  echo ">>> vLLM not ready after 20 min"; return 1
}

stop_vllm () {
  # Graceful SIGTERM to the whole process group. NEVER SIGKILL a vLLM server:
  # the orphaned engine-core subprocess keeps holding GPU memory.
  local wp; wp=$(cat "$VPID_FILE" 2>/dev/null || true)
  [ -n "$wp" ] && kill -TERM -"$(ps -o pgid= -p "$wp" 2>/dev/null | tr -d ' ')" 2>/dev/null || true
  for i in $(seq 1 24); do pgrep -f "vllm serve" >/dev/null || break; sleep 5; done
}

run_one () {  # $1 = task class name
  local task="$1" ttag="" RUN
  case "$task" in FlatTerrainTask) ttag="" ;; *) ttag="$(echo "${task%Task}" | tr 'A-Z' 'a-z')_" ;; esac
  RUN="agentx_${ttag}${TAG}_b${BUDGET}_s${SEED}"
  if [ -f "$WORK/runs/$RUN/result.json" ]; then echo ">>> $RUN already done, skip"; return; fi
  # every real MPC evaluation (rule sequence -> reward) is appended here
  export SINGULARITYENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
  export APPTAINERENV_VALUEFN_LOG="$WORK/vf_${RUN}.jsonl"
  : > "$WORK/vf_${RUN}.jsonl"
  export LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
  echo ">>> $(date +%F_%H:%M) START $RUN ($task)"
  bash "$ROOT/run_design_agent.sh" \
    --task "$task" --mode agentx \
    --model "$MODEL_NAME" --llm-base-url "http://localhost:$PORT/v1" \
    --temperature "$TEMP" --max-tokens "$MAXTOK" \
    --no-noise --opt-seed 0 --mpc-procs "$MPCPROCS" \
    --max-rule-seq-len "$MAXLEN_SEQ" --budget "$BUDGET" --iterations "$ITERS" \
    --ls-rounds "$LSR" --neighbors "$NEIGHBORS" \
    --output-root "$WORK/runs" --run-name "$RUN" \
    --explore-seed "$SEED" --llm-seed "$SEED" --llm-cache "$WORK/cache_${RUN}" \
    > "$WORK/${RUN}.log" 2>&1
  echo "    $(date +%H:%M) $(grep 'DONE mode=' "$WORK/${RUN}.log" | tail -1 || echo 'no DONE line -- check the log')"
}

if [ "$SERVE" = "1" ]; then start_vllm || { stop_vllm; exit 1; }; fi
for t in $TERRAINS; do run_one "$t"; done
if [ "$SERVE" = "1" ]; then stop_vllm; fi
echo ">>> ALL DONE $(date +%F_%H:%M)"
