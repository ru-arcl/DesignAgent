"""Torch-free value-gate for agentx (runs inside the RoboGrammar singularity container: numpy only).
Loads the exported ensemble and predicts reward for candidate designs BEFORE MPC, so the agent can
propose many and simulate only the promising few. predict() returns (mean, std); std = ensemble spread
-> optional uncertainty exploration.
"""
import os, json, numpy as np
_HERE = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, _HERE)
from vf_features import featurize, STRUCT

def _silu(x):
    return x / (1.0 + np.exp(-x))

class ValueGate:
    def __init__(self, npz=None, tmeans=None):
        npz = npz or os.path.join(_HERE, "valuefn_np.npz")
        tmj = tmeans or os.path.join(_HERE, "tmeans.json")
        z = np.load(npz)
        self.ymu = float(z["ymu"]); self.ysd = float(z["ysd"]); self.M = int(z["n_members"])
        self.members = []
        for mi in range(self.M):
            self.members.append({
                "emb": z[f"m{mi}_emb"],
                "W": [z[f"m{mi}_w{li}"] for li in range(3)],
                "b": [z[f"m{mi}_b{li}"] for li in range(3)],
            })
        self.tmeans = json.load(open(tmj)) if os.path.exists(tmj) else {}
        self.ok = True

    def _feat(self, seq, terrain, struct):
        tm = {k: self.tmeans.get(k, {}).get(terrain, 0.0) for k in STRUCT}
        x, ti = featurize(seq, terrain, struct=struct, terrain_means=tm)
        return x, ti

    def _fwd(self, m, x, ti):
        h = np.concatenate([x, m["emb"][ti]])
        h = _silu(m["W"][0] @ h + m["b"][0])
        h = _silu(m["W"][1] @ h + m["b"][1])
        return float(m["W"][2] @ h + m["b"][2])

    def predict(self, seq, terrain, struct=None):
        x, ti = self._feat(seq, terrain, struct or {"seq_len": len(seq), "n_distinct_rules": len(set(seq))})
        outs = np.array([self._fwd(m, x, ti) for m in self.members])
        return float(outs.mean() * self.ysd + self.ymu), float(outs.std() * self.ysd)

    def predict_batch(self, items, terrain):
        """items: list of (seq, struct_dict|None). Returns (means[N], stds[N])."""
        mu, sd = [], []
        for seq, st in items:
            m, s = self.predict(seq, terrain, st); mu.append(m); sd.append(s)
        return np.array(mu), np.array(sd)

    def select(self, items, terrain, keep_frac=0.34, explore=0.25, min_keep=1):
        """Return indices to actually MPC: top by (mean + explore*std). keep_frac of the batch."""
        mu, sd = self.predict_batch(items, terrain)
        score = mu + explore * sd
        n = len(items); m = max(min_keep, int(round(n * keep_frac)))
        return list(np.argsort(-score)[:m]), mu, sd


if __name__ == "__main__":                      # smoke test
    g = ValueGate()
    print("loaded gate, members=", g.M, "ymu=%.3f ysd=%.3f" % (g.ymu, g.ysd))
    for t in ["flat", "ridged", "wall", "lake"]:
        m, s = g.predict([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 14, 15], t)
        print(f"  {t}: pred_reward={m:.3f} +- {s:.3f}")
