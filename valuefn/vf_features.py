"""Shared featurisation for the condition-based value function.
Used by BOTH training (train_valuefn.py) and the agentx value-gate (design_agent.py) so the model
sees identical inputs in both places. Every feature is available BEFORE running MPC: the rule sequence
itself + cheap graph-construction stats. reward / forward_velocity are the (excluded) MPC labels.
"""
import numpy as np

VOCAB = 20                                   # RoboGrammar rule ids 0..19
TERRAINS = ["flat", "ridged", "wall", "lake", "gap"]
TERR_IDX = {t: i for i, t in enumerate(TERRAINS)}

# structural feature keys (cheap; computed from the built graph, no simulation) + robust norm consts
STRUCT = ["seq_len", "n_distinct_rules", "n_components", "total_volume",
          "link_count", "graph_node_count", "self_collision"]
_NORM = {"seq_len": 25.0, "n_distinct_rules": 20.0, "n_components": 15.0, "total_volume": 0.01,
         "link_count": 15.0, "graph_node_count": 10.0, "self_collision": 1.0}

def bag_of_rules(seq):
    h = np.zeros(VOCAB, np.float32)
    for r in seq:
        if 0 <= r < VOCAB:
            h[r] += 1.0
    return h

def struct_vec(d, terrain_means=None):
    """d: dict with any subset of STRUCT keys (missing -> terrain mean or 0). Normalised."""
    out = np.zeros(len(STRUCT), np.float32)
    for i, k in enumerate(STRUCT):
        v = d.get(k)
        if v is None:
            v = (terrain_means or {}).get(k, 0.0)
        out[i] = float(v) / _NORM[k]
    return out

def featurize(seq, terrain, struct=None, terrain_means=None):
    """Return (x_dense, terr_idx). x_dense = [bag_hist_normed(20) | struct(7)]."""
    bag = bag_of_rules(seq)
    bag = bag / max(bag.sum(), 1.0)          # composition (length-invariant)
    s = struct_vec(struct or {"seq_len": len(seq), "n_distinct_rules": len(set(seq))}, terrain_means)
    x = np.concatenate([bag, s]).astype(np.float32)
    return x, TERR_IDX.get(terrain, 0)

FEAT_DIM = VOCAB + len(STRUCT)               # 27
N_TERR = len(TERRAINS)
