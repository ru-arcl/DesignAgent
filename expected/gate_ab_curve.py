#!/usr/bin/env python3
"""Best-so-far reward as a function of CHARGED MPC evaluations, for the matched
experience-gate A/B pair (the two curves of the "Experience gate ablation on Flat"
figure).

Each line of a per-evaluation log (`vf_*.jsonl`) is one real MPC simulation that was
charged against the budget, so the line index IS the evaluation count.

  # the shipped artefacts
  python3 expected/gate_ab_curve.py

  # your own reproduction
  python3 expected/gate_ab_curve.py --gated work/vf_g2_thr_flat_gemma4_b350_s0.jsonl \
                                    --ungated work/vf_g2_off_flat_gemma4_b350_s0.jsonl

Standard library only.
"""
from __future__ import print_function

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
MARKS = (10, 20, 30, 40, 50, 100, 150)

# The 500-evaluation reference point does NOT come from either A/B run: both stop
# at ~150 evaluations of their 350 budget. It is the separate full-budget ungated
# run (the same one reproduced by reproduce_gemma4_flat.sh).
FULL_BUDGET_REF = 6.074227490946647
FULL_BUDGET_RUN = "agentx_gemma4_b2000_s0 (budget 2000, 411 charged evaluations, ungated)"


def curve(path):
    rewards = []
    with open(path, "r") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line).get("reward")
            except ValueError:
                continue
            if r is not None:
                rewards.append(float(r))
    best_so_far, m = [], float("-inf")
    for r in rewards:
        m = max(m, r)
        best_so_far.append(m)
    return rewards, best_so_far


def report(label, path):
    if not os.path.exists(path):
        print("%-8s MISSING: %s" % (label, path))
        return None
    rewards, run = curve(path)
    if not run:
        print("%-8s EMPTY: %s" % (label, path))
        return None
    final = run[-1]
    first = min(i + 1 for i, v in enumerate(run) if abs(v - final) < 1e-9)
    print("%-8s charged MPC evaluations = %d   final best = %.4f   (first reached at evaluation %d)"
          % (label, len(run), final, first))
    cells = ["@%-4d %.4f" % (n, run[n - 1]) for n in MARKS if n <= len(run)]
    print("         best-so-far: " + "   ".join(cells))
    return run


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gated", default=os.path.join(HERE, "gate_ablation", "gated", "mpc_evals.jsonl"))
    ap.add_argument("--ungated", default=os.path.join(HERE, "gate_ablation", "ungated", "mpc_evals.jsonl"))
    args = ap.parse_args()

    print("Experience-gate ablation on Flat -- gemma-4-31b-it, seeds (explore/llm/opt) = 0/0/0,")
    print("budget 350 real MPC evaluations, identical in both arms except the gate.\n")
    g = report("GATED", args.gated)
    print()
    u = report("UNGATED", args.ungated)

    if g and u:
        print()
        for n in (30, 50):
            if n <= len(g) and n <= len(u):
                print("  at %3d charged evaluations : gated %.4f  vs  ungated %.4f   (gain %+.4f)"
                      % (n, g[n - 1], u[n - 1], g[n - 1] - u[n - 1]))
        print()
        print("  full-budget reference (SEPARATE RUN, not part of this A/B pair):")
        print("    %s" % FULL_BUDGET_RUN)
        print("    best reward %.4f at ~500 evaluations" % FULL_BUDGET_REF)
        n = 50 if len(g) >= 50 else len(g)
        print("    the gated run reaches %.1f%% of that at %d charged evaluations "
              "(one tenth of the budget)" % (100.0 * g[n - 1] / FULL_BUDGET_REF, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
