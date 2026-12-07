#!/usr/bin/env bash
# ============================================================================
#  SMOKE TEST -- run this BEFORE committing to a multi-hour reproduction.
# ============================================================================
# Four checks, in increasing cost. No GPU and no language model are involved.
#
#   1. host tools           container runtime + python3 present
#   2. container imports    pyrobotdesign, tasks, design_search import inside the image
#   3. terrain mounting     all 12 DesignArena terrains resolve as attributes of `tasks`
#   4. one deterministic evaluation
#                           simulate the reported champion design of the Gemma-4/Flat
#                           run and check the reward equals the shipped value exactly
#
# Step 4 is a single MPC evaluation: about 10-60 seconds on 8 cores.
#
#   bash smoke_test.sh
set -uo pipefail

ROOT="${DESIGNBENCH_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
export DESIGNBENCH_ROOT="$ROOT"
SIF="${ROBOGRAMMAR_SIF:-$ROOT/robogrammar.sif}"
MPCPROCS="${MPCPROCS:-8}"
FAIL=0
ok ()   { echo "  [ OK ] $*"; }
bad ()  { echo "  [FAIL] $*"; FAIL=1; }

echo "=== 1/4  host tools ==============================================="
if [ -n "${CONTAINER_RUNTIME:-}" ]; then RT="$CONTAINER_RUNTIME"
elif command -v singularity >/dev/null 2>&1; then RT=singularity
elif command -v apptainer   >/dev/null 2>&1; then RT=apptainer
elif command -v docker      >/dev/null 2>&1; then RT=docker
else RT=""; fi
[ -n "$RT" ] && ok "container runtime: $RT ($("$RT" --version 2>&1 | head -1))" \
             || bad "no singularity / apptainer / docker on PATH"
command -v python3 >/dev/null 2>&1 && ok "host python3: $(python3 -V 2>&1)" || bad "no python3 on PATH"
if [ "$RT" = singularity ] || [ "$RT" = apptainer ]; then
  [ -f "$SIF" ] && ok "container image: $SIF ($(du -Lh "$SIF" | cut -f1))" \
                || { bad "container image not found: $SIF -- build it first (see README.md)"; exit 1; }
fi

echo
echo "=== 2/4  container imports ========================================"
OUT=$(bash "$ROOT/singularity_python.sh" -c '
import sys
import pyrobotdesign as rd
import tasks, design_search, numpy
print("PYTHON", sys.version.split()[0])
print("NUMPY", numpy.__version__)
print("PYROBOTDESIGN ok")
' 2>&1)
echo "$OUT" | sed "s/^/       /"
echo "$OUT" | grep -q "PYROBOTDESIGN ok" && ok "compiled bindings import cleanly" \
                                         || bad "pyrobotdesign / tasks failed to import"

echo
echo "=== 3/4  DesignArena terrain mounting ============================="
# llm_optimizer.load_robogrammar_dependencies() is what mounts terrains/db_terrains.py
# onto the container's `tasks` module; ask it directly which task classes resolve.
OUT=$(bash "$ROOT/singularity_python.sh" -c "
import sys, os
sys.path.insert(0, os.environ['DESIGNBENCH_ROOT'])
from pathlib import Path
import llm_optimizer as L
ctx = L.load_robogrammar_dependencies(Path('/app'))
t = ctx['tasks']
names = ['FlatTerrainTask','RidgedTerrainTask','WallTerrainTask','FrozenLakeTask',
         'GapTerrainTask','SteppedTerrainTask','HillTerrainTask',
         'BeamsTask','LooseGravelTask','SlipperySlopeTask','BalanceBeamTask','BoulderFieldTask']
miss = [n for n in names if not hasattr(t, n)]
print('TERRAINS_FOUND', len(names) - len(miss), '/', len(names))
print('MISSING', miss)
" 2>&1)
echo "$OUT" | sed "s/^/       /"
echo "$OUT" | grep -q "TERRAINS_FOUND 12 / 12" \
  && ok "all 12 terrains resolve (7 from RoboGrammar + 5 from terrains/db_terrains.py)" \
  || bad "terrain mounting failed -- check terrains/db_terrains.py and DESIGNBENCH_ROOT"

echo
echo "=== 4/4  one deterministic MPC evaluation ========================="
SEQ='[0,1,2,3,4,5,16,18,1,2,4,5,16,18,11,10,10,9,8,7,13,9,8,6]'
EXPECT=6.074227490946647
echo "       design  : $SEQ"
echo "       task    : FlatTerrainTask   (--no-noise, --opt-seed 0)"
echo "       expected: $EXPECT   (from expected/gemma4_flat/result.json)"
OUT=$(bash "$ROOT/singularity_python.sh" "$ROOT/llm_optimizer.py" evaluate \
        --rule-sequence-json "$SEQ" \
        --task FlatTerrainTask \
        --grammar-file /app/data/designs/grammar_apr30.dot \
        --repo-root /app \
        --mpc-procs "$MPCPROCS" --opt-seed 0 --no-noise 2>&1 | tail -1)
GOT=$(printf '%s' "$OUT" | python3 -c "
import json,sys
try:
    print(json.load(sys.stdin).get('actual_reward'))
except Exception:
    print('PARSE_ERROR')
" 2>/dev/null)
echo "       got     : $GOT"
python3 -c "
import sys
g, e = '$GOT', $EXPECT
try:
    ok = abs(float(g) - e) < 1e-9
except Exception:
    ok = False
sys.exit(0 if ok else 1)
" && ok "reward matches the shipped value exactly -- the evaluator is deterministic" \
  || bad "reward differs. A small difference means a different pyrobotdesign build; a large one means a broken build."

echo
if [ "$FAIL" = 0 ]; then
  echo "SMOKE TEST PASSED -- the environment is ready for a full reproduction."
else
  echo "SMOKE TEST FAILED -- fix the items marked [FAIL] before running a reproduction."
fi
exit "$FAIL"
