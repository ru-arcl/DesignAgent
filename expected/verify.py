#!/usr/bin/env python3
"""Verify a DesignAgent run against the shipped ground-truth artefacts.

  # print a shipped reference
  python3 expected/verify.py --expected expected/gemma4_flat
  python3 expected/verify.py --expected expected/opus_flat

  # compare your own run against it
  python3 expected/verify.py --expected expected/gemma4_flat \
                             --run work/runs/agentx_gemma4_b2000_s0

The comparison covers the best reward, the best rule sequence, the number of charged
MPC evaluations and the number of agent steps. It deliberately does NOT compare the
LLM token counts: in offline replay mode every response is served from the cache, so a
replayed run reports calls=0, cache_hits=N and zero tokens while the original run
reports calls=N, cache_hits=0. That difference is expected and harmless.

Standard library only; runs on Python 3.6+ (inside or outside the container).
"""
from __future__ import print_function

import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TOL = 1e-9  # the run is deterministic, so we expect an exact float match


def load(path):
    with open(path, "r") as fh:
        return json.load(fh)


def summarize(result, label):
    best = result.get("best") or {}
    cfg = result.get("config") or {}
    tok = result.get("llm_tokens") or {}
    print("--- %s ---" % label)
    print("  task                : %s" % cfg.get("task"))
    print("  model               : %s" % cfg.get("model"))
    print("  mode                : %s" % result.get("mode"))
    print("  budget              : %s   (cap on real MPC evaluations)" % cfg.get("budget"))
    print("  seeds               : explore=%s llm=%s opt=%s  temperature=%s"
          % (cfg.get("explore_seed"), cfg.get("llm_seed"), cfg.get("opt_seed"), cfg.get("temperature")))
    print("  best reward         : %.15g" % best.get("score"))
    print("  best rule_sequence  : %s" % (best.get("rule_sequence"),))
    print("  evaluations_spent   : %s" % result.get("evaluations_spent"))
    print("  agent steps         : %s" % result.get("steps"))
    print("  LLM calls / tokens  : %s / %s" % (tok.get("calls"), tok.get("total")))
    print("  archive size        : %s" % ((result.get("archive") or {}).get("count")))
    return best


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="",
                    help="directory of YOUR run (the one holding result.json); "
                         "omit to only print the shipped reference")
    ap.add_argument("--expected", default=os.path.join(HERE, "gemma4_flat"),
                    help="shipped reference: a result.json, or a directory holding one "
                         "(default: expected/gemma4_flat)")
    args = ap.parse_args()

    ref_json = args.expected
    if os.path.isdir(ref_json):
        ref_json = os.path.join(ref_json, "result.json")
    if not os.path.exists(ref_json):
        print("ERROR: %s not found." % ref_json, file=sys.stderr)
        return 2
    ref = load(ref_json)
    ref_best = summarize(ref, "SHIPPED REFERENCE (%s)" % ref_json)

    if not args.run:
        print("\nNo --run given; nothing to compare. Pass --run <your run dir> after reproducing.")
        return 0

    run_json = args.run
    if os.path.isdir(run_json):
        run_json = os.path.join(run_json, "result.json")
    if not os.path.exists(run_json):
        print("\nERROR: %s not found." % run_json, file=sys.stderr)
        return 2

    got = load(run_json)
    print()
    got_best = summarize(got, "YOUR RUN (%s)" % run_json)

    print()
    ok = True
    dr = abs(float(got_best.get("score")) - float(ref_best.get("score")))
    if dr <= TOL:
        print("  [OK]   best reward matches exactly (%.15g)" % ref_best.get("score"))
    else:
        ok = False
        print("  [DIFF] best reward %.15g vs expected %.15g   (delta %.3g)"
              % (got_best.get("score"), ref_best.get("score"), dr))

    if list(got_best.get("rule_sequence") or []) == list(ref_best.get("rule_sequence") or []):
        print("  [OK]   best rule_sequence matches exactly")
    else:
        ok = False
        print("  [DIFF] best rule_sequence differs")
        print("         got      %s" % (got_best.get("rule_sequence"),))
        print("         expected %s" % (ref_best.get("rule_sequence"),))

    for key in ("evaluations_spent", "steps"):
        if got.get(key) == ref.get(key):
            print("  [OK]   %s == %s" % (key, ref.get(key)))
        else:
            ok = False
            print("  [DIFF] %s: got %s, expected %s" % (key, got.get(key), ref.get(key)))

    print()
    if ok:
        print("RESULT: EXACT MATCH -- the run reproduces the reported reward %.4f."
              % float(ref_best.get("score")))
        return 0
    print("RESULT: MISMATCH. This is EXPECTED when the LLM cache was not used\n"
          "(sampling temperature 0.5 gives a different trajectory each time); it is\n"
          "NOT expected in offline replay mode (REPLAY=1), where every LLM response\n"
          "is served from expected/llm_cache/ and the MPC evaluator is deterministic\n"
          "(--no-noise --opt-seed 0).")
    return 1


if __name__ == "__main__":
    sys.exit(main())
