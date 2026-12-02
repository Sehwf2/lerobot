"""Fit the task-risk model and pick the step-count thresholds from shadow logs (vlabench_adaptive.py --as_mode shadow).

Per inference (first inference of an episode excluded: no task signals), comparing each branch with the native
10-step chunk of the same observation / noise over the 10 executed actions:
  err        mean |a - a_native| (normalized, 10 x 7)
  rot_jit    rotation path length (wrapped, post-processed) / native's  -> > 1 = action-to-action jitter
  grip_flip  any executed action whose gripper open/closed state differs from native
"hard" (the 2-NFE coarse result is not acceptable) = err_coarse > --err_thr or rot_jit_coarse > --jit_thr or
grip_flip_coarse.
Task risk: logistic regression on z-scored log1p(s), 5-fold CV grouped by episode (out-of-fold R for every evaluation);
reported with AUC per signal. Local signal: AUC of -c and kappa.
Policies (simulated on the logged branch results; native = 0 error, NFE 10):
  always_coarse, always_fine, local_only (theta only), task_only (R > r -> native else coarse), combined (theta_base,
  alpha, risk_hi grid). For each: mean NFE, P(hard accepted as coarse), mean / p95 err, mean rot_jit.
The combined setting with the lowest hard-acceptance rate at mean NFE <= --target_nfe is written (with the risk
model refit on all data) to <dir>/adaptive_params.json for --as_mode closed.
usage: python fit_risk.py <dir with shard*/adaptive_shadow.npz or adaptive_shadow.npz> [--target_nfe 5]
"""

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from adaptive_flow import SIGNALS, AdaptiveConfig, TaskRiskConfig  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--err_thr", type=float, default=0.05)
ap.add_argument("--jit_thr", type=float, default=1.5)
ap.add_argument("--target_nfe", type=float, default=5.0)
ap.add_argument("--l2", type=float, default=1e-2)
A = ap.parse_args()

files = sorted(glob.glob(os.path.join(A.dir, "shard*", "adaptive_shadow.npz"))) or [os.path.join(A.dir, "adaptive_shadow.npz")]
D, off = {}, 0
for f in files:
    d = np.load(f, allow_pickle=False)
    for k in d.files:
        if k in ("cfg", "force"):
            continue
        v = d[k] + off if k == "ep" else d[k]
        D[k] = np.concatenate([D[k], v]) if k in D else v
    off = D["ep"].max() + 1
keep = ~D["first"].astype(bool)
n = int(keep.sum())
E = 10


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def rot_path(p):
    return np.abs(wrap(np.diff(p[:, :E, 3:6], axis=1))).sum((1, 2))


nb, pb = D["n_base"][keep], D["p_base"][keep]
M = {}
for br in ("coarse", "fine"):
    nc, pc = D[f"n_{br}"][keep], D[f"p_{br}"][keep]
    M[br] = {"err": np.abs(nc[:, :E] - nb[:, :E]).mean((1, 2)),
             "rot_jit": rot_path(pc) / np.maximum(rot_path(pb), 1e-6),
             "grip_flip": ((pc[:, :E, 6] >= 0.1) != (pb[:, :E, 6] >= 0.1)).any(1)}
hard = (M["coarse"]["err"] > A.err_thr) | (M["coarse"]["rot_jit"] > A.jit_thr) | M["coarse"]["grip_flip"]
S = np.stack([D[k][keep] for k in SIGNALS], 1).astype(np.float64)
X = np.log1p(np.maximum(S, 0))
c, kappa, ep = D["c"][keep], D["kappa"][keep], D["ep"][keep]


def auc(score, y):
    y = y.astype(bool)
    if y.all() or (~y).all():
        return float("nan")
    r = np.argsort(np.argsort(score)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def fit_lr(X, y, l2):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(X.shape[1]), 0.0
    for _ in range(3000):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        gw, gb = Z.T @ (p - y) / len(y) + l2 * w, (p - y).mean()
        w -= 0.5 * gw
        b -= 0.5 * gb
    return w, b, mu, sd


def predict(X, w, b, mu, sd):
    return 1 / (1 + np.exp(-(((X - mu) / sd) @ w + b)))


eps = np.unique(ep)
rng = np.random.default_rng(0)
fold = dict(zip(rng.permutation(eps), np.arange(len(eps)) % 5))
R = np.zeros(n)
for k in range(5):
    te = np.array([fold[e] == k for e in ep])
    w, b, mu, sd = fit_lr(X[~te], hard[~te].astype(float), A.l2)
    R[te] = predict(X[te], w, b, mu, sd)

rep = {"inferences": n, "episodes": int(len(eps)), "hard_rate": round(float(hard.mean()), 3),
       "label": {"err_thr": A.err_thr, "jit_thr": A.jit_thr},
       "branch_quality": {br: {"mean_err": round(float(M[br]["err"].mean()), 4),
                               "p95_err": round(float(np.percentile(M[br]["err"], 95)), 4),
                               "rot_jit_median": round(float(np.median(M[br]["rot_jit"])), 3),
                               "grip_flip_rate": round(float(M[br]["grip_flip"].mean()), 3)} for br in M},
       "auc_hard": {**{k: round(auc(X[:, i], hard), 3) for i, k in enumerate(SIGNALS)},
                    "R_task_cv": round(auc(R, hard), 3), "neg_c": round(auc(-c, hard), 3),
                    "kappa": round(auc(kappa, hard), 3)}}


def simulate(branch):
    nfe = np.where(branch == "coarse", 2, np.where(branch == "fine", 9, 10))
    err = np.where(branch == "coarse", M["coarse"]["err"], np.where(branch == "fine", M["fine"]["err"], 0.0))
    jit = np.where(branch == "coarse", M["coarse"]["rot_jit"], np.where(branch == "fine", M["fine"]["rot_jit"], 1.0))
    return {"mean_nfe": round(float(nfe.mean()), 2), "hard_accepted": round(float((hard & (branch == "coarse")).mean()), 4),
            "mean_err": round(float(err.mean()), 4), "p95_err": round(float(np.percentile(err, 95)), 4),
            "mean_rot_jit": round(float(jit.mean()), 3), "frac": {b: round(float((branch == b).mean()), 3)
                                                                   for b in ("coarse", "fine", "native")}}


pol = {"always_coarse": simulate(np.full(n, "coarse")), "always_fine": simulate(np.full(n, "fine"))}
qs = np.quantile(c, np.linspace(0.02, 0.98, 49))
for th in qs:
    pol[f"local_only theta={th:.4f}"] = simulate(np.where(c >= th, "coarse", "fine"))
for r in np.quantile(R, np.linspace(0.05, 0.95, 19)):
    pol[f"task_only r={r:.3f}"] = simulate(np.where(R > r, "native", "coarse"))
best = None
for th in qs:
    for al in (0.0, 0.01, 0.02, 0.05, 0.1, 0.2):
        for rh in (0.6, 0.7, 0.8, 0.9, 1.01):
            theta = th + al * R
            br = np.where(R > rh, "native", np.where(c >= theta, "coarse", "fine"))
            sim = simulate(br)
            key = f"combined theta={th:.4f} alpha={al} risk_hi={rh}"
            pol[key] = sim
            if sim["mean_nfe"] <= A.target_nfe and (best is None or (sim["hard_accepted"], sim["mean_err"]) <
                                                    (pol[best[0]]["hard_accepted"], pol[best[0]]["mean_err"])):
                best = (key, th, al, rh)


def frontier(prefix):
    """lowest hard-acceptance per mean-NFE bucket for a policy family"""
    out = {}
    for k, v in pol.items():
        if k.startswith(prefix):
            bkt = round(v["mean_nfe"])
            if bkt not in out or v["hard_accepted"] < out[bkt][1]["hard_accepted"]:
                out[bkt] = (k, v)
    return {b: out[b] for b in sorted(out)}


rep["policies_fixed"] = {k: pol[k] for k in ("always_coarse", "always_fine")}
rep["frontier"] = {fam: {str(b): {"setting": k, **v} for b, (k, v) in frontier(fam).items()}
                   for fam in ("local_only", "task_only", "combined")}
print(json.dumps({k: rep[k] for k in ("inferences", "episodes", "hard_rate", "branch_quality", "auc_hard",
                                      "policies_fixed")}, indent=1))
for fam, fr in rep["frontier"].items():
    print(f"--- {fam}: NFE bucket -> hard accepted / mean err / setting")
    for b, v in fr.items():
        print(f"  {b:>3s}  {v['hard_accepted']:.4f}  {v['mean_err']:.4f}  {v['setting']}")
if best:
    w, b, mu, sd = fit_lr(X, hard.astype(float), A.l2)
    cfg = AdaptiveConfig(theta_base=float(best[1]), alpha=float(best[2]), risk_hi=float(best[3]),
                         risk=TaskRiskConfig(w=w.tolist(), b=float(b), mean=mu.tolist(), std=sd.tolist()))
    json.dump(cfg.to_dict(), open(os.path.join(A.dir, "adaptive_params.json"), "w"), indent=1)
    rep["chosen"] = {"setting": best[0], **pol[best[0]], "risk_w": dict(zip(SIGNALS, np.round(w, 3).tolist()))}
    print("chosen:", json.dumps(rep["chosen"]))
json.dump(rep, open(os.path.join(A.dir, "fit_report.json"), "w"), indent=1)
