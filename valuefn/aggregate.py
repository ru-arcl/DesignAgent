#!/usr/bin/env python3
"""Aggregate every real-MPC evaluation logged across the project into ONE clean dataset for the
condition-based value function + the similarity/reward landscape plot.

Sources (all share the SAME deterministic-MPC evaluator + the SAME RoboGrammar rule vocab 0..19):
  - work/vf_agentx_*.jsonl      (DesignAgent runs; richest: rule_sequence + structural features)
  - work/vf_robomorph_*.jsonl   (RoboMorph-style efficient runs)
  - work/robogrammar_runs/*/mcts_*.csv  (native MCTS; rule_seq + reward, terrain from dir)
GLSO evals are graph-space (adj/attr, no rule_sequence) -> logged separately, not merged here.

Output: valuefn/dataset.jsonl  — one row per (rule_sequence, terrain, reward, cheap features).
Every input feature is available BEFORE running MPC (rule sequence + graph construction), so a model
trained on this can screen proposals without a simulation. reward/forward_velocity are the MPC label.
"""
import json, glob, os, csv, re
from collections import defaultdict

ROOT = os.environ.get("DESIGNBENCH_ROOT",
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "valuefn/dataset.jsonl")

# canonical terrain names (task string -> short id used as the model's condition)
TERR = {"FlatTerrainTask": "flat", "RidgedTerrainTask": "ridged", "WallTerrainTask": "wall",
        "FrozenLakeTask": "lake", "NewGapTerrainTask": "gap", "NewRidgedTerrainTask": "ridged"}

VOCAB = 20  # rule ids 0..19

def bag_of_rules(seq):
    h = [0] * VOCAB
    for r in seq:
        if 0 <= r < VOCAB:
            h[r] += 1
    return h

def robogrammar_terrain(short):
    return {"flat": "flat", "ridged": "ridged", "wall": "wall", "lake": "lake"}.get(short)

rows = []
seen_src = defaultdict(int)

# ---- 1) agentx + robomorph vf jsonl ------------------------------------------------
for f in glob.glob(os.path.join(ROOT, "work/vf_agentx_*.jsonl")) + \
         glob.glob(os.path.join(ROOT, "work/vf_robomorph_*.jsonl")):
    src = "agentx" if "agentx" in f else "robomorph"
    for line in open(f):
        try:
            d = json.loads(line)
        except Exception:
            continue
        seq = d.get("rule_sequence")
        rew = d.get("reward")
        terr = TERR.get(d.get("task"))
        if not seq or rew is None or terr is None:
            continue
        rob = d.get("robot") or {}
        rows.append({
            "seq": seq, "terrain": terr, "reward": float(rew),
            "valid": bool(d.get("valid", True)),
            "n_components": d.get("n_components"),
            "total_volume": d.get("total_volume"),
            "n_distinct_rules": d.get("n_distinct_rules", len(set(seq))),
            "seq_len": len(seq),
            "link_count": rob.get("link_count"),
            "graph_node_count": rob.get("graph_node_count"),
            "self_collision": 1 if rob.get("self_collision") else 0,
            "src": src,
        })
        seen_src[src] += 1

# ---- 2) RoboGrammar MCTS csv (rule_seq has internal commas -> csv module) -----------
for csvf in glob.glob(os.path.join(ROOT, "work/robogrammar_runs/*/mcts_*.csv")):
    short = os.path.basename(os.path.dirname(csvf))
    terr = robogrammar_terrain(short)
    if terr is None:
        continue
    for r in csv.reader(open(csvf)):
        if not r or r[0] == "iteration":
            continue
        try:
            seq = json.loads(r[1]); rew = float(r[-1])
        except Exception:
            continue
        rows.append({
            "seq": seq, "terrain": terr, "reward": rew, "valid": True,
            "n_components": None, "total_volume": None,
            "n_distinct_rules": len(set(seq)), "seq_len": len(seq),
            "link_count": None, "graph_node_count": None, "self_collision": 0,
            "src": "robogrammar",
        })
        seen_src["robogrammar"] += 1

# ---- write --------------------------------------------------------------------------
os.makedirs(os.path.dirname(OUT), exist_ok=True)
with open(OUT, "w") as w:
    for r in rows:
        r["bag"] = bag_of_rules(r["seq"])
        w.write(json.dumps(r) + "\n")

# ---- summary ------------------------------------------------------------------------
by_terr = defaultdict(int)
for r in rows:
    by_terr[r["terrain"]] += 1
print(f"dataset.jsonl: {len(rows)} rows")
print("  by source:", dict(seen_src))
print("  by terrain:", dict(by_terr))
valid = [r for r in rows if r["valid"] and r["reward"] > -1.99]
print(f"  valid (reward>-1.99): {len(valid)}")
