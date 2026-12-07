#!/usr/bin/env python3
"""Export the trained winner to a torch-free .npz so the agentx value-gate can run inside the
RoboGrammar singularity container (numpy only, no torch). Ensemble-MLP weights + terrain embedding
+ reward norm + struct-imputation means. Run with the qwenvllm python (has torch)."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
from vf_features import FEAT_DIM, N_TERR
ROOT = os.environ.get("DESIGNBENCH_ROOT",
                     os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PT = os.environ.get("VF_PT", os.path.join(ROOT, "valuefn/valuefn.pt"))
NPZ = os.environ.get("VF_NPZ", os.path.join(ROOT, "valuefn/valuefn_np.npz"))
ck = torch.load(PT, map_location="cpu", weights_only=False)
assert ck["winner"] == "ensemble", "exporter currently handles the ensemble winner"
out = {"ymu": np.float32(ck["ymu"]), "ysd": np.float32(ck["ysd"]), "n_members": len(ck["ensemble_state"])}
for mi, sd in enumerate(ck["ensemble_state"]):
    out[f"m{mi}_emb"] = sd["emb.weight"].numpy()
    # net: 0 Linear(.,128), 3 Linear(128,128), 5 Linear(128,1)  (SiLU/Dropout have no params)
    for li, key in [(0, "net.0"), (1, "net.3"), (2, "net.5")]:
        out[f"m{mi}_w{li}"] = sd[f"{key}.weight"].numpy()
        out[f"m{mi}_b{li}"] = sd[f"{key}.bias"].numpy()
np.savez(NPZ, **out)
# struct-imputation means -> json (referenced by the gate for missing features)
json.dump(ck["tmeans"], open(os.path.join(ROOT, "valuefn/tmeans.json"), "w"))
print("exported %s (members=%d) + tmeans.json" % (NPZ, out["n_members"]))
