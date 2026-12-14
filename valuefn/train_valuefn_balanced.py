#!/usr/bin/env python3
"""Rebalanced value-net: the dataset is severely reward-imbalanced (85% in [3,5), only 1.0% >=5.5, 0.04% >=6),
so the plain net regresses to the ~4.06 mean and can't resolve the winners a gate needs. Fix = reward-bin
inverse-frequency SAMPLE WEIGHTS in the loss (upweight rare high-reward). Same held-out split as train_valuefn.py
for an apples-to-apples tail comparison. Saves valuefn_balanced.pt (+ npz via export)."""
import json, os, math, random
import numpy as np
import torch, torch.nn as nn
from scipy.stats import spearmanr
import sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vf_features import featurize, FEAT_DIM, N_TERR, STRUCT

def _open_dataset(path):
    """The shipped dataset is gzipped (it is 15 MB raw); accept either form transparently."""
    import gzip
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise IOError("dataset not found: %s (or %s.gz)" % (path, path))


torch.manual_seed(0); np.random.seed(0); random.seed(0)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("DESIGNBENCH_ROOT", os.path.dirname(HERE))
DS = os.path.join(ROOT, "valuefn/dataset.jsonl")
ALPHA = float(os.environ.get("VF_BAL_ALPHA", "0.8"))   # weight = (1/count)^ALPHA ; 0=off, 1=full inverse-freq
WCAP  = float(os.environ.get("VF_BAL_CAP", "30"))       # cap per-sample weight (avoid 16 top samples dominating)
DEV = "cpu"; TE = 8

# ---- identical load + split to train_valuefn.py ----
raw = []
for line in _open_dataset(DS):
    d = json.loads(line)
    if d["reward"] <= -1.99 and not d["valid"]:
        continue
    raw.append(d)
random.shuffle(raw)
cut = int(0.85 * len(raw)); train_rows, test_rows = raw[:cut], raw[cut:]
tmeans = {}
for k in STRUCT:
    by = {}
    for d in train_rows:
        v = d.get(k)
        if v is not None: by.setdefault(d["terrain"], []).append(float(v))
    tmeans[k] = {t: float(np.mean(vs)) for t, vs in by.items()}
def to_xy(rows):
    X, T, Y = [], [], []
    for d in rows:
        tm = {k: tmeans[k].get(d["terrain"], 0.0) for k in STRUCT}
        x, ti = featurize(d["seq"], d["terrain"], struct={k: d.get(k) for k in STRUCT}, terrain_means=tm)
        X.append(x); T.append(ti); Y.append(d["reward"])
    return (torch.tensor(np.array(X)), torch.tensor(T), torch.tensor(np.array(Y), dtype=torch.float32))
Xtr, Ttr, Ytr = to_xy(train_rows); Xte, Tte, Yte = to_xy(test_rows)
ymu, ysd = Ytr.mean().item(), Ytr.std().item()
Ztr = (Ytr - ymu) / ysd

# ---- reward-bin inverse-frequency sample weights (the rebalancing) ----
edges = np.array([3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0])
ytr_np = Ytr.numpy(); binid = np.digitize(ytr_np, edges)
counts = np.bincount(binid, minlength=len(edges) + 1).astype(float)
w_bin = (1.0 / np.maximum(counts, 1)) ** ALPHA
w = w_bin[binid]; w = w / w.mean(); w = np.clip(w, 0, WCAP); w = w / w.mean()
Wtr = torch.tensor(w, dtype=torch.float32)
print(f"train {len(Xtr)} test {len(Xte)}  ALPHA={ALPHA} CAP={WCAP}")
print("bin counts:", {f"{e}": int(c) for e, c in zip(list(edges)+['inf'], counts)})
print("mean weight by bin:", {f"<{edges[i]}" if i < len(edges) else ">=6": round(float(w[binid==i].mean()),2) for i in range(len(edges)+1) if (binid==i).any()})

def metrics(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    r2 = 1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()
    rho = spearmanr(true, pred).correlation
    rmse = math.sqrt(((true - pred) ** 2).mean()); return r2, rho, rmse

class MLP(nn.Module):
    def __init__(self):
        super().__init__(); self.emb = nn.Embedding(N_TERR, TE)
        self.net = nn.Sequential(nn.Linear(FEAT_DIM + TE, 128), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    def forward(self, x, t): return self.net(torch.cat([x, self.emb(t)], 1)).squeeze(-1)

def train_mlp(seed):
    torch.manual_seed(seed)
    net = MLP().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    lossf = nn.SmoothL1Loss(reduction="none")
    idx = np.random.RandomState(seed).randint(0, len(Xtr), len(Xtr))  # bootstrap
    xb, tb, zb, wb = Xtr[idx], Ttr[idx], Ztr[idx], Wtr[idx]
    for ep in range(60):
        net.train(); perm = torch.randperm(len(xb))
        for i in range(0, len(xb), 512):
            j = perm[i:i + 512]; opt.zero_grad()
            l = (lossf(net(xb[j], tb[j]), zb[j]) * wb[j]).mean()
            l.backward(); opt.step()
    net.eval(); return net

ens = [train_mlp(s) for s in range(5)]
with torch.no_grad():
    preds = np.stack([(m(Xte, Tte).numpy() * ysd + ymu) for m in ens])
ens_pred = preds.mean(0)
yte = Yte.numpy(); m = metrics(ens_pred, yte)
print(f"\n[Balanced Ensemble] R²={m[0]:.3f} Spearman={m[1]:.3f} RMSE={m[2]:.3f}")

def tail_report(pred, true, tag):
    err = pred - true
    print(f"  {tag} pred_gap by TRUE bin:")
    for lo, hi in [(-9,4),(4,5),(5,5.5),(5.5,9)]:
        mm=(true>=lo)&(true<hi)
        if mm.sum(): print(f"    [{lo},{hi}) n={mm.sum():4d} bias={err[mm].mean():+.3f}")
    # recall of true>=5.5 at fixed tau
    for tau in [5.0, 5.2]:
        hi=true>=5.5
        if hi.sum(): print(f"    recall(true>=5.5) kept at tau={tau}: {((pred>=tau)&hi).sum()}/{hi.sum()} = {100*((pred>=tau)&hi).mean()/hi.mean():.0f}%   (skip rate {100*(pred<tau).mean():.0f}%)")

print("\n=== BALANCED net tail calibration (held-out) ===")
tail_report(ens_pred, yte, "balanced")

# ---- compare to OLD net on the same held-out ----
try:
    ck = torch.load(os.path.join(HERE, "valuefn.pt"), map_location="cpu", weights_only=False)
    class OM(nn.Module):
        def __init__(s):
            super().__init__(); s.emb=nn.Embedding(N_TERR,TE)
            s.net=nn.Sequential(nn.Linear(FEAT_DIM+TE,128),nn.SiLU(),nn.Dropout(0.1),nn.Linear(128,128),nn.SiLU(),nn.Linear(128,1))
        def forward(s,x,t): return s.net(torch.cat([x,s.emb(t)],1)).squeeze(-1)
    oms=[]
    for sd in ck["ensemble_state"]:
        o=OM(); o.load_state_dict(sd); o.eval(); oms.append(o)
    with torch.no_grad():
        op=np.stack([(o(Xte,Tte).numpy()*ck["ysd"]+ck["ymu"]) for o in oms]).mean(0)
    mo=metrics(op,yte)
    print(f"\n[OLD net] R²={mo[0]:.3f} Spearman={mo[1]:.3f} RMSE={mo[2]:.3f}")
    print("=== OLD net tail calibration (same held-out) ===")
    tail_report(op, yte, "old")
except Exception as e:
    print("old-net compare skipped:", e)

# ---- save balanced checkpoint (same schema as valuefn.pt for export_npz reuse) ----
out = os.path.join(HERE, "valuefn_balanced.pt")
torch.save({"ensemble_state": [mm.state_dict() for mm in ens], "tmeans": tmeans,
            "ymu": ymu, "ysd": ysd, "winner": "ensemble"}, out)
print("\nsaved", out)
