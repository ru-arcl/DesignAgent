#!/usr/bin/env python3
"""Was a run's reported champion already found inside the paper's 500-evaluation budget?

Several runs were LAUNCHED with a generous cap (--budget 2000) but the number the
paper reports is only legitimate at the paper's 500-evaluation budget if the champion
design was already discovered by evaluation 500. This script checks that.

It uses the agent's OWN budget counter (the `spent` field of iterations.json), NOT the
line index of the per-evaluation log: the log also records local-search re-evaluations
that are served from the agent's memo cache and are therefore not charged against the
budget, so a line index would overstate the spend.

For each run it finds the FIRST iteration whose `best_after` equals the run's final
best, and reports the `spent` value recorded for that iteration. `spent` is written at
the END of the iteration, so the reported number is an UPPER BOUND on the evaluation
index at which the champion actually appeared (the champion is usually found in one of
the local-search rounds partway through that iteration).

  python3 expected/champion_budget_check.py                         # the shipped runs
  python3 expected/champion_budget_check.py --run work/runs/agentx_gemma4_b2000_s0
  python3 expected/champion_budget_check.py --runs-dir work/runs    # scan a whole directory

Standard library only.
"""
from __future__ import print_function

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ISO_BUDGET = 500


def check(run_dir):
    res = os.path.join(run_dir, "result.json")
    itf = os.path.join(run_dir, "iterations.json")
    if not (os.path.exists(res) and os.path.exists(itf)):
        return None
    try:
        r = json.load(open(res))
        its = json.load(open(itf))
    except ValueError:
        return None
    best = (r.get("best") or {}).get("score")
    if best is None or not isinstance(its, list):
        return None
    hit = None
    for e in its:
        ba = e.get("best_after")
        # best_after is rounded to 4 decimals in the log; compare at that precision
        if ba is not None and abs(round(float(ba), 4) - round(float(best), 4)) < 5e-5:
            hit = e.get("spent")
            break
    return {
        "run": os.path.basename(os.path.abspath(run_dir)),
        "best": float(best),
        "champion_at_spent": hit,
        "evaluations_spent": r.get("evaluations_spent"),
        "budget": (r.get("config") or {}).get("budget"),
    }


def show(row):
    if row is None:
        return False
    hit = row["champion_at_spent"]
    ok = hit is not None and hit <= ISO_BUDGET
    print("%-34s best %7.4f   champion first reached at spent <= %-5s "
          "(run spent %-5s of budget %-5s)   %s"
          % (row["run"], row["best"], hit, row["evaluations_spent"], row["budget"],
             "WITHIN the %d-evaluation budget" % ISO_BUDGET if ok
             else "NEEDS MORE THAN %d evaluations" % ISO_BUDGET))
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="", help="a single run directory (holding result.json)")
    ap.add_argument("--runs-dir", default="", help="a directory of run directories to scan")
    args = ap.parse_args()

    targets = []
    if args.run:
        targets = [args.run]
    elif args.runs_dir:
        targets = sorted(d for d in glob.glob(os.path.join(args.runs_dir, "*")) if os.path.isdir(d))
    else:
        # default: the runs shipped in expected/
        targets = [os.path.join(HERE, "gemma4_flat"),
                   os.path.join(HERE, "opus_flat"),
                   os.path.join(HERE, "gate_ablation", "gated")]

    rows = [check(t) for t in targets]
    if not any(r is not None for r in rows):
        print("No run with both result.json and iterations.json found.", file=sys.stderr)
        return 2
    all_ok = True
    for row in rows:
        if row is None:
            continue
        all_ok = show(row) and all_ok
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
