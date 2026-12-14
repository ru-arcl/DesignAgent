#!/usr/bin/env python3
"""Phase C — a single terrain-conditioned value function V(design, terrain) -> reward, trained on all
real-MPC evals. Two architectures compared on a held-out split; the winner (by rank-correlation, what a
screening gate needs) is saved for the agentx value-gate.

  CVAE      : conditional prior p(z|c), encoder q(z|c,r), decoder p(r|z,c). Sampling z gives an
              uncertainty band -> lets the gate keep uncertain-but-maybe-good designs.
  Ensemble  : 5 MLPs c->r; mean = prediction, member-spread = uncertainty. Usually best point/rank acc.
  (Diffusion is overkill for a scalar target -> not used; CVAE is the right pick of the two suggested.)

condition c = [normalised rule-histogram(20) | cheap struct feats(7) | terrain embedding]. All available
before MPC. We ALSO report the gate payoff: from N proposals, MPC only the model's top-m -> best reward
kept vs oracle -> proves more designs can be tried per MPC call.
"""
import json, os, sys, math, random
import numpy as np
import torch, torch.nn as nn
from scipy.stats import spearmanr
sys.path.insert(0, os.path.dirname(__file__))
from vf_features import featurize, FEAT_DIM, N_TERR, STRUCT, TERR_IDX

def _open_dataset(path):
    """The shipped dataset is gzipped (it is 15 MB raw); accept either form transparently."""
    import gzip
    if os.path.exists(path):
        return open(path)
    if os.path.exists(path + ".gz"):
        return gzip.open(path + ".gz", "rt")
    raise IOError("dataset not found: %s (or %s.gz)" % (path, path))


torch.manual_seed(0); np.random.seed(0); random.seed(0)
torch.set_num_threads(4)
ROOT = os.environ.get("DESIGNBENCH_ROOT",
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DS = os.path.join(ROOT, "valuefn/dataset.jsonl")
CKPT = os.path.join(ROOT, "valuefn/valuefn.pt")
DEV = "cpu"

# ---- load rows, compute terrain-means for struct imputation (train rows only) -------
raw = []
for line in _open_dataset(DS):
    d = json.loads(line)
    if d["reward"] <= -1.99 and not d["valid"]:
        continue                     # drop hard-invalid sentinels; keep genuine low rewards
    raw.append(d)
random.shuffle(raw)
cut = int(0.85 * len(raw)); train_rows, test_rows = raw[:cut], raw[cut:]

tmeans = {}                          # per-terrain mean of each struct key (from train)
for k in STRUCT:
    by = {}
    for d in train_rows:
        v = d.get(k)
        if v is not None:
            by.setdefault(d["terrain"], []).append(float(v))
    tmeans[k] = {t: float(np.mean(vs)) for t, vs in by.items()}

def to_xy(rows):
    X, T, Y = [], [], []
    for d in rows:
        tm = {k: tmeans[k].get(d["terrain"], 0.0) for k in STRUCT}
        x, ti = featurize(d["seq"], d["terrain"],
                          struct={k: d.get(k) for k in STRUCT}, terrain_means=tm)
        X.append(x); T.append(ti); Y.append(d["reward"])
    return (torch.tensor(np.array(X)), torch.tensor(T), torch.tensor(np.array(Y), dtype=torch.float32))

Xtr, Ttr, Ytr = to_xy(train_rows); Xte, Tte, Yte = to_xy(test_rows)
ymu, ysd = Ytr.mean().item(), Ytr.std().item()
Ztr = (Ytr - ymu) / ysd
print(f"train {len(Xtr)}  test {len(Xte)}  feat_dim {FEAT_DIM}  reward mu={ymu:.3f} sd={ysd:.3f}")

TE = 8   # terrain embedding dim

def metrics(pred, true):
    pred, true = np.asarray(pred), np.asarray(true)
    r2 = 1 - ((true - pred) ** 2).sum() / ((true - true.mean()) ** 2).sum()
    rho = spearmanr(true, pred).correlation
    rmse = math.sqrt(((true - pred) ** 2).mean())
    return r2, rho, rmse

def gate_payoff(pred, true, N=24, keep=0.33, trials=400):
    """Simulate: draw N designs, MPC only the model's top-m=keep*N, record best reward kept vs oracle."""
    pred, true = np.asarray(pred), np.asarray(true); n = len(true); m = max(1, int(N * keep))
    kept, oracle, rnd = [], [], []
    for _ in range(trials):
        idx = np.random.choice(n, N, replace=False)
        top = idx[np.argsort(-pred[idx])[:m]]
        kept.append(true[top].max()); oracle.append(true[idx].max()); rnd.append(true[idx[:m]].max())
    return np.mean(kept), np.mean(oracle), np.mean(rnd), m

# ===================== Model A: Ensemble MLP =========================================
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(N_TERR, TE)
        self.net = nn.Sequential(nn.Linear(FEAT_DIM + TE, 128), nn.SiLU(), nn.Dropout(0.1),
                                 nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    def forward(self, x, t):
        return self.net(torch.cat([x, self.emb(t)], 1)).squeeze(-1)

def train_mlp(seed):
    torch.manual_seed(seed)
    net = MLP().to(DEV); opt = torch.optim.Adam(net.parameters(), 1e-3, weight_decay=1e-5)
    lossf = nn.SmoothL1Loss()
    idx = np.random.RandomState(seed).randint(0, len(Xtr), len(Xtr))  # bootstrap
    xb, tb, zb = Xtr[idx], Ttr[idx], Ztr[idx]
    for ep in range(60):
        net.train(); perm = torch.randperm(len(xb))
        for i in range(0, len(xb), 512):
            j = perm[i:i + 512]; opt.zero_grad()
            loss = lossf(net(xb[j], tb[j]), zb[j]); loss.backward(); opt.step()
    net.eval();  return net

ens = [train_mlp(s) for s in range(5)]
with torch.no_grad():
    preds = np.stack([(m(Xte, Tte).numpy() * ysd + ymu) for m in ens])
ens_pred, ens_std = preds.mean(0), preds.std(0)
mA = metrics(ens_pred, Yte.numpy())
print(f"[Ensemble-MLP]  R²={mA[0]:.3f}  Spearman={mA[1]:.3f}  RMSE={mA[2]:.3f}")

# ===================== Model B: CVAE ================================================
class CVAE(nn.Module):
    def __init__(self, zc=8):
        super().__init__(); self.zc = zc
        self.emb = nn.Embedding(N_TERR, TE); C = FEAT_DIM + TE
        self.enc = nn.Sequential(nn.Linear(C + 1, 128), nn.SiLU(), nn.Linear(128, 2 * zc))
        self.prior = nn.Sequential(nn.Linear(C, 128), nn.SiLU(), nn.Linear(128, 2 * zc))
        self.dec = nn.Sequential(nn.Linear(C + zc, 128), nn.SiLU(), nn.Linear(128, 128), nn.SiLU(), nn.Linear(128, 1))
    def c(self, x, t):
        return torch.cat([x, self.emb(t)], 1)
    def forward(self, x, t, r):
        c = self.c(x, t)
        mu, lv = self.enc(torch.cat([c, r[:, None]], 1)).chunk(2, 1)
        pmu, plv = self.prior(c).chunk(2, 1)
        z = mu + torch.randn_like(mu) * (0.5 * lv).exp()
        rhat = self.dec(torch.cat([c, z], 1)).squeeze(-1)
        kl = (0.5 * (plv - lv + ((lv.exp() + (mu - pmu) ** 2) / plv.exp()) - 1)).sum(1).mean()
        return rhat, kl
    @torch.no_grad()
    def predict(self, x, t, K=16):
        c = self.c(x, t); pmu, plv = self.prior(c).chunk(2, 1)
        rs = []
        for _ in range(K):
            z = pmu + torch.randn_like(pmu) * (0.5 * plv).exp()
            rs.append(self.dec(torch.cat([c, z], 1)).squeeze(-1))
        R = torch.stack(rs); return R.mean(0).numpy(), R.std(0).numpy()

cv = CVAE().to(DEV); opt = torch.optim.Adam(cv.parameters(), 1e-3, weight_decay=1e-5)
beta = 0.2
for ep in range(80):
    cv.train(); perm = torch.randperm(len(Xtr))
    for i in range(0, len(Xtr), 512):
        j = perm[i:i + 512]; opt.zero_grad()
        rhat, kl = cv(Xtr[j], Ttr[j], Ztr[j])
        loss = nn.functional.smooth_l1_loss(rhat, Ztr[j]) + beta * kl
        loss.backward(); opt.step()
cv.eval()
cvm, cvs = cv.predict(Xte, Tte); cv_pred = cvm * ysd + ymu
mB = metrics(cv_pred, Yte.numpy())
print(f"[CVAE]          R²={mB[0]:.3f}  Spearman={mB[1]:.3f}  RMSE={mB[2]:.3f}")

# ---- pick winner by Spearman (ranking is what the gate needs) -----------------------
win = "ensemble" if mA[1] >= mB[1] else "cvae"
wp = ens_pred if win == "ensemble" else cv_pred
print(f"\nWINNER: {win}")
for tag, p in [("ensemble", ens_pred), ("cvae", cv_pred)]:
    k, o, rnd, m = gate_payoff(p, Yte.numpy())
    print(f"  gate[{tag}] N=24 keep top-{m}: best-kept {k:.3f} vs oracle {o:.3f} vs random-keep {rnd:.3f}  "
          f"(recovers {100*(k-rnd)/(o-rnd+1e-9):.0f}% of the oracle-over-random gap)")

# ---- per-terrain rank corr of the winner -------------------------------------------
print("per-terrain Spearman (winner):")
for t, ti in TERR_IDX.items():
    mm = (Tte.numpy() == ti)
    if mm.sum() > 30:
        print(f"  {t:6s} n={mm.sum():5d}  ρ={spearmanr(Yte.numpy()[mm], wp[mm]).correlation:.3f}")

# ---- save winner (+ imputation stats + norm) for the agentx gate --------------------
ck = {"winner": win, "ymu": ymu, "ysd": ysd, "tmeans": tmeans,
      "metrics": {"ensemble": mA, "cvae": mB}}
if win == "ensemble":
    ck["ensemble_state"] = [m.state_dict() for m in ens]
else:
    ck["cvae_state"] = cv.state_dict()
torch.save(ck, CKPT)
print("saved", CKPT)
