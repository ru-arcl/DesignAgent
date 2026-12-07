#!/usr/bin/env bash
# Run the DesignAgent INSIDE the RoboGrammar container (Python 3.8 + argparse
# polyfill + the compiled `pyrobotdesign` bindings). Every argument is passed
# straight through to design_agent.py.
#
#   bash run_design_agent.sh --task FlatTerrainTask --mode agentx ...
#
# Environment:
#   DESIGNBENCH_ROOT   root of this package (default: the directory of this script)
#   ROBOGRAMMAR_SIF    container image      (default: $DESIGNBENCH_ROOT/robogrammar.sif)
#   CONTAINER_RUNTIME  singularity | apptainer | docker   (default: autodetect)
#   LLM_API_KEY        forwarded into the container ("EMPTY" is fine for a local vLLM)
set -euo pipefail

ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
SIF="${ROBOGRAMMAR_SIF:-$ROOT/robogrammar.sif}"
IMAGE="${ROBOGRAMMAR_IMAGE:-robogrammar:latest}"   # docker path only

# In-container PYTHONPATH: the py3.8 polyfill (host side, bind-mounted), the
# compiled bindings and RoboGrammar's design_search package (container side).
PYPATH="$ROOT/.py38_polyfill:/app/build/examples/python_bindings:/app/examples/design_search"

if [ -z "${CONTAINER_RUNTIME:-}" ]; then
  if   command -v singularity >/dev/null 2>&1; then CONTAINER_RUNTIME=singularity
  elif command -v apptainer   >/dev/null 2>&1; then CONTAINER_RUNTIME=apptainer
  elif command -v docker      >/dev/null 2>&1; then CONTAINER_RUNTIME=docker
  else echo "ERROR: no singularity / apptainer / docker on PATH" >&2; exit 1; fi
fi

# Forward the API key through the runtime's env-passthrough prefix so it never
# appears on a command line (and therefore never in `ps` output or a log).
export LLM_API_KEY="${LLM_API_KEY:-EMPTY}"
export SINGULARITYENV_LLM_API_KEY="$LLM_API_KEY"
export APPTAINERENV_LLM_API_KEY="$LLM_API_KEY"

case "$CONTAINER_RUNTIME" in
  singularity|apptainer)
    [ -f "$SIF" ] || { echo "ERROR: container image not found: $SIF -- build it first (see README.md)" >&2; exit 1; }
    exec "$CONTAINER_RUNTIME" exec --bind "$ROOT:$ROOT" \
      --env DESIGNBENCH_ROOT="$ROOT" \
      --env PYTHONPATH="$PYPATH" \
      --env ROBOT_DESIGN_DATA_DIR=/app/data/ \
      --env OPENAI_API_KEY=dummy \
      "$SIF" python3 "$ROOT/design_agent.py" "$@"
    ;;
  docker)
    # --network host so http://localhost:8000/v1 (the vLLM server on the host)
    # is reachable from inside the container.
    exec docker run --rm --network host \
      -v "$ROOT:$ROOT" -w "$ROOT" \
      -u "$(id -u):$(id -g)" \
      -e DESIGNBENCH_ROOT="$ROOT" \
      -e PYTHONPATH="$PYPATH" \
      -e ROBOT_DESIGN_DATA_DIR=/app/data/ \
      -e OPENAI_API_KEY=dummy \
      -e LLM_API_KEY \
      `# value inherited from this shell's environment, never placed on the command line` \
      "$IMAGE" python3 "$ROOT/design_agent.py" "$@"
    ;;
  *)
    echo "ERROR: unknown CONTAINER_RUNTIME=$CONTAINER_RUNTIME" >&2; exit 1 ;;
esac
