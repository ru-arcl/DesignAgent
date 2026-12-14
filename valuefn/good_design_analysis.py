#!/usr/bin/env python3
"""What makes a GOOD design? Compare structural features + rule usage of high-reward vs low-reward designs
(flat), so agentx can be biased toward the winning recipe (a design-feature 'hardness'/prior) and intensify
search near good designs. Outputs a feature-contrast table + which rules winners use more."""
import json, os, numpy as np
from collections import defaultdict

def _open_dataset(path):
    """The shipped dataset is gzipped (it is 15 MB raw); accept either form transparently."""
    import gzip
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise IOError("dataset not found: %s (or %s.gz)" % (path, path))

ROOT = os.environ.get("DESIGNBENCH_ROOT",
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
rows = [json.loads(l) for l in _open_dataset(os.path.join(ROOT, "valuefn/dataset.jsonl"))]
flat = [d for d in rows if d.get("terrain") == "flat" and d.get("valid") and d.get("reward", -9) > -1.99]
r = np.array([d["reward"] for d in flat])
hi = r >= np.percentile(r, 95)   # top 5% (good designs)
lo = r <= np.percentile(r, 50)   # bottom half
print(f"flat n={len(flat)}  good(top5%: reward>={np.percentile(r,95):.2f}) n={hi.sum()}  low(<=p50) n={lo.sum()}")

STRUCT = ["seq_len", "n_distinct_rules", "n_components", "total_volume", "link_count", "graph_node_count", "self_collision"]
print("\n=== structural features: GOOD vs LOW (mean) + correlation with reward ===")
print(f"  {'feature':18s} {'good(top5%)':>12s} {'low(<=p50)':>12s} {'corr w/ reward':>16s}")
feat_dir = {}
for k in STRUCT:
    vals = np.array([float(d.get(k) or 0) for d in flat], float)
    g = vals[hi].mean(); l = vals[lo].mean()
    corr = np.corrcoef(vals, r)[0, 1]
    feat_dir[k] = (g, l, corr)
    print(f"  {k:18s} {g:12.2f} {l:12.2f} {corr:+16.3f}")

# rule usage: fraction of GOOD vs LOW designs that CONTAIN each rule, and mean count per design
print("\n=== rule usage: winners vs low (mean occurrences per design; Δ = good-low) ===")
VOCAB = 20
def rule_counts(mask):
    cnt = np.zeros(VOCAB)
    subset = [d for d, m in zip(flat, mask) if m]
    for d in subset:
        for rl in d["seq"]:
            if 0 <= rl < VOCAB: cnt[rl] += 1
    return cnt / max(1, len(subset))
gc = rule_counts(hi); lc = rule_counts(lo)
order = np.argsort(-(gc - lc))
print(f"  {'rule':>4s} {'good/ design':>12s} {'low/design':>11s} {'Δ':>7s}")
for rl in list(order[:6]) + list(order[-4:]):
    print(f"  {rl:>4d} {gc[rl]:12.2f} {lc[rl]:11.2f} {gc[rl]-lc[rl]:+7.2f}")

# a compact 'good recipe' the agent can target (ranges from the winners)
print("\n=== GOOD-DESIGN RECIPE (percentile band of the top-5%) — target for agentx hardness prior ===")
recipe = {}
for k in ["seq_len", "n_components", "total_volume", "link_count", "n_distinct_rules"]:
    vals = np.array([float(d.get(k) or 0) for d in flat if d["reward"] >= np.percentile(r, 95)], float)
    recipe[k] = [round(float(np.percentile(vals, 25)), 2), round(float(np.percentile(vals, 75)), 2)]
    print(f"  {k:18s} IQR of winners = {recipe[k]}")
top_rules = [int(x) for x in order[:6]]
recipe["favored_rules"] = top_rules
print(f"  favored_rules (winners use more): {top_rules}")
json.dump(recipe, open(os.path.join(ROOT, "valuefn/good_recipe.json"), "w"), indent=2)
print("\nsaved good_recipe.json")
