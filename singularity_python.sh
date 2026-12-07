#!/usr/bin/env bash
# Evaluator shim: run an arbitrary python command INSIDE the RoboGrammar container
# so it can import the compiled `pyrobotdesign` bindings.
#
# Only needed when llm_optimizer.py is driven from OUTSIDE the container (it then
# shells out one evaluation at a time). The reproduction in README.md does NOT use
# this path -- run_design_agent.sh already runs the whole agent in-container.
#
# Wire it in with:  --evaluator-python <path to this script>
# (or export ROBOGRAMMAR_PYTHON_EXECUTABLE=<path to this script>). The optimizer
# then invokes:
#   <this> <llm_optimizer.py> evaluate --rule-sequence-json ... --task ... --repo-root /app
set -euo pipefail
ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SIF="${ROBOGRAMMAR_SIF:-$ROOT/robogrammar.sif}"
RUNTIME="${CONTAINER_RUNTIME:-singularity}"
exec "$RUNTIME" exec \
  --bind "$ROOT:$ROOT" \
  --env DESIGNBENCH_ROOT="$ROOT" \
  --env PYTHONPATH="$ROOT/.py38_polyfill:/app/build/examples/python_bindings:/app/examples/design_search" \
  --env ROBOT_DESIGN_DATA_DIR=/app/data/ \
  "$SIF" python3 "$@"
