"""Out-of-sample check of a fitted adaptive-step rule on another shadow run, plus that run's baseline SR.

Applies the parameters fitted on the calibration run (adaptive_params*.json from fit_risk.py: risk weights,
standardization, theta_base, alpha, risk_hi) unchanged to the test shadow logs and reports, with the same metrics and
"hard" labels as fit_risk.py: AUC of R / -c / kappa, and the simulated policy (mean NFE, hard accepted, mean / p95
error, rotation jitter, branch mix) next to always-coarse / always-fine / local-only at the same theta.
Baseline: success rate of the shadow run (the robot ran the native 10-step chunk), per task, PhysicsError excluded.
usage: python eval_rule.py <test shadow dir> <params.json> [--err_thr 0.05] [--jit_thr 1.5]
"""

import argparse
import glob
import json
import math
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adaptive_flow import SIGNALS  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("params")
ap.add_argument("--err_thr", type=float, default=0.05)
ap.add_argument("--jit_thr", type=float, default=1.5)
A = ap.parse_args()
P = json.load(open(A.params))

# ---- baseline SR
per = defaultdict(list)
excl = 0
for f in sorted(glob.glob(os.path.join(A.dir, "shard*", "*.jsonl"))):
    for line in open(f):
        r = json.loads(line)
        if r.get("error"):
            excl += 1
            continue
        per[r["task"]].append(bool(r["success"]))
tot = [x for v in per.values() for x in v]
p = sum(tot) / len(tot)
print(f"baseline SR {100 * p:.1f}% ({sum(tot)}/{len(tot)}), 95% CI +-{196 * math.sqrt(p * (1 - p) / len(tot)):.1f} pt, "
      f"excluded {excl}")
for t in sorted(per):
    print(f"  {t:22s} {sum(per[t]):2d}/{len(per[t])}")

# ---- shadow logs
D, off = {}, 0
for f in sorted(glob.glob(os.path.join(A.dir, "shard*", "adaptive_shadow.npz"))):
    d = np.load(f)
    for k in d.files:
        if k in ("cfg", "force"):
            continue
        v = d[k] + off if k == "ep" else d[k]
        D[k] = np.concatenate([D[k], v]) if k in D else v
    off = D["ep"].max() + 1
keep = ~D["first"].astype(bool)
E = 10


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_path(x):
    return np.abs(wrap(np.diff(x[:, :E, 3:6], axis=1))).sum((1, 2))


nb, pb = D["n_base"][keep], D["p_base"][keep]
M = {}
for br in ("coarse", "fine"):
    nc, pc = D[f"n_{br}"][keep], D[f"p_{br}"][keep]
    M[br] = {"err": np.abs(nc[:, :E] - nb[:, :E]).mean((1, 2)), "rot_jit": rot_path(pc) / np.maximum(rot_path(pb), 1e-6),
             "grip_flip": ((pc[:, :E, 6] >= 0.1) != (pb[:, :E, 6] >= 0.1)).any(1)}
hard = (M["coarse"]["err"] > A.err_thr) | (M["coarse"]["rot_jit"] > A.jit_thr) | M["coarse"]["grip_flip"]
X = np.log1p(np.maximum(np.stack([D[k][keep] for k in SIGNALS], 1), 0))
rk = P["risk"]
R = 1 / (1 + np.exp(-(((X - np.array(rk["mean"])) / np.array(rk["std"])) @ np.array(rk["w"]) + rk["b"])))
c, kappa = D["c"][keep], D["kappa"][keep]


def auc(score, y):
    y = y.astype(bool)
    r = np.argsort(np.argsort(score)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def sim(branch):
    nfe = np.where(branch == "coarse", 2, np.where(branch == "fine", 9, 10))
    err = np.where(branch == "coarse", M["coarse"]["err"], np.where(branch == "fine", M["fine"]["err"], 0.0))
    jit = np.where(branch == "coarse", M["coarse"]["rot_jit"], np.where(branch == "fine", M["fine"]["rot_jit"], 1.0))
    return {"mean_nfe": round(float(nfe.mean()), 2), "hard_accepted": round(float((hard & (branch == "coarse")).mean()), 3),
            "mean_err": round(float(err.mean()), 4), "p95_err": round(float(np.percentile(err, 95)), 4),
            "mean_rot_jit": round(float(jit.mean()), 3),
            "frac": {b: round(float((branch == b).mean()), 3) for b in ("coarse", "fine", "native")}}


theta = P["theta_base"] + P["alpha"] * R
rule = np.where(R > P["risk_hi"], "native", np.where(c >= theta, "coarse", "fine"))
out = {"params": os.path.basename(A.params), "inferences": int(keep.sum()), "hard_rate": round(float(hard.mean()), 3),
       "auc_hard": {"R_task": round(auc(R, hard), 3), "neg_c": round(auc(-c, hard), 3), "kappa": round(auc(kappa, hard), 3),
                    **{k: round(auc(X[:, i], hard), 3) for i, k in enumerate(SIGNALS)}},
       "branch_quality": {br: {"mean_err": round(float(M[br]["err"].mean()), 4),
                               "median_err": round(float(np.median(M[br]["err"])), 4),
                               "rot_jit_median": round(float(np.median(M[br]["rot_jit"])), 3),
                               "grip_flip_rate": round(float(M[br]["grip_flip"].mean()), 3)} for br in M},
       "fitted_rule": sim(rule), "local_only_same_theta": sim(np.where(c >= P["theta_base"], "coarse", "fine")),
       "always_coarse": sim(np.full(len(c), "coarse")), "always_fine": sim(np.full(len(c), "fine"))}
print(json.dumps(out, indent=1))
json.dump(out, open(os.path.join(A.dir, f"eval_{os.path.splitext(os.path.basename(A.params))[0]}.json"), "w"), indent=1)
