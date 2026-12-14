#!/usr/bin/env bash
# Run DesignAgent inside the RoboGrammar container. Arguments go straight to design_agent.py,
# so the method, backbone, terrain and gate are all chosen by flags:
#
#   bash run.sh --task FlatTerrainTask --model gemma-4-31b-it --llm-base-url http://localhost:8000/v1
#   bash run.sh --mode robomorph-style ...        # the RoboMorph-style baseline
#   bash run.sh --gate on ...                     # with the experience gate
#   bash run.sh python <script.py> [args]         # any python command inside the container
#
# Environment:
#   ROBOGRAMMAR_SIF     container image (default: ./robogrammar.sif)
#   CONTAINER_RUNTIME   singularity | apptainer | docker (default: autodetect)
#   LLM_API_KEY_FILE    file holding the API key of a remote endpoint (or export LLM_API_KEY)
#   LLM_DROP_PARAMS, LLM_EXTRA_BODY, LLM_TIMEOUT   optional client settings, forwarded as is
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SIF="${ROBOGRAMMAR_SIF:-$ROOT/robogrammar.sif}"
IMAGE="${ROBOGRAMMAR_IMAGE:-robogrammar:latest}"   # docker only
PYPATH="$ROOT/.py38_polyfill:/app/build/examples/python_bindings:/app/examples/design_search"

if [ "${1:-}" = python ]; then shift; CMD=(python3 "$@"); else CMD=(python3 "$ROOT/design_agent.py" "$@"); fi

if [ -z "${CONTAINER_RUNTIME:-}" ]; then
  for rt in singularity apptainer docker; do
    command -v "$rt" >/dev/null 2>&1 && { CONTAINER_RUNTIME=$rt; break; }
  done
fi
[ -n "${CONTAINER_RUNTIME:-}" ] || { echo "ERROR: no singularity / apptainer / docker on PATH" >&2; exit 1; }

# The key is passed through the runtime's environment, never on a command line.
if [ -n "${LLM_API_KEY_FILE:-}" ]; then LLM_API_KEY="$(cat "$LLM_API_KEY_FILE")"; fi
export LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
FWD=(LLM_API_KEY LLM_DROP_PARAMS LLM_EXTRA_BODY LLM_TIMEOUT)

case "$CONTAINER_RUNTIME" in
  singularity|apptainer)
    [ -f "$SIF" ] || { echo "ERROR: container image not found: $SIF (see README, section 3.3)" >&2; exit 1; }
    for v in "${FWD[@]}"; do
      if [ -n "${!v:-}" ]; then export "SINGULARITYENV_$v=${!v}" "APPTAINERENV_$v=${!v}"; fi
    done
    exec "$CONTAINER_RUNTIME" exec --bind "$ROOT:$ROOT" --pwd "$ROOT" \
      --env DESIGNBENCH_ROOT="$ROOT" --env PYTHONPATH="$PYPATH" \
      --env ROBOT_DESIGN_DATA_DIR=/app/data/ --env OPENAI_API_KEY=dummy \
      "$SIF" "${CMD[@]}" ;;
  docker)
    ENVS=(); for v in "${FWD[@]}"; do if [ -n "${!v:-}" ]; then ENVS+=(-e "$v"); fi; done
    exec docker run --rm --network host -v "$ROOT:$ROOT" -w "$ROOT" -u "$(id -u):$(id -g)" \
      -e DESIGNBENCH_ROOT="$ROOT" -e PYTHONPATH="$PYPATH" \
      -e ROBOT_DESIGN_DATA_DIR=/app/data/ -e OPENAI_API_KEY=dummy ${ENVS[@]+"${ENVS[@]}"} \
      "$IMAGE" "${CMD[@]}" ;;
  *) echo "ERROR: unknown CONTAINER_RUNTIME=$CONTAINER_RUNTIME" >&2; exit 1 ;;
esac
