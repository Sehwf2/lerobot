"""Idea B: how many VLM layers does the post-hoc grasp-failure detector need? (early exit for the verification pass)

Events and the 'after' timing as lead_time_risk.py (lead -1): grasp anchored at the closing chunk a, feature from the
inference a+1 that already sees the result. The t2i normalized entropy of layer l only needs layers 0..l to be computed,
so a detector that uses layers 0..k-1 costs k / 18 of the VLM forward (the prefill of the image + text tokens).
For k = 1..18 (prefix of layers) and feature kinds delta (T[a+1] - T[a]), abs (T[a+1]), both: L2 logistic regression
(train_focus_risk.fit) trained on robocasa_atomic_seen + robocasa_mixed20, 5-fold episode CV there, frozen test on
robocasa_confirm3000 (AUC, 95 % bootstrap CI over episodes, within-task AUC). Also single layers (only layer l).
usage: python layer_prefix_risk.py   (CPU, existing stage1.npz / frames.npz only)
"""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_focus_risk import auc, fit, score  # noqa: E402

E = "eval_logs/focus_entropy"
TRAIN, TEST = [f"{E}/robocasa_atomic_seen", f"{E}/robocasa_mixed20"], [f"{E}/robocasa_confirm3000"]
NL, NH = 18, 8


def load(B):  # same events as lead_time_risk.load, feature rows at a (before) and a+1 (after)
    d = np.load(os.path.join(B, "stage1.npz"), allow_pickle=True)
    C, M = list(d["conds"]), list(d["metrics"])
    T = d["R"][:, C.index("orig"), M.index("t2i_H")].reshape(len(d["R"]), -1)
    out, off = [], 0
    for pi, p in enumerate(sorted(glob.glob(os.path.join(B, "part*")))):
        f = np.load(os.path.join(p, "frames.npz"))
        info = json.load(open(os.path.join(p, "eval_info.json")))
        tn = [t["task_group"] for t in info["per_task"] for _ in t["metrics"]["successes"]]
        for e, task in zip(list(dict.fromkeys(f["episode"].tolist())), tn):
            k = np.where(f["episode"] == e)[0]
            g = f["state"][k, 14]
            for a in range(len(k) - 3):
                if not (g[a] > 0.03 and g[a + 1] <= 0.03):
                    continue
                if 0.005 < g[a + 1] < 0.035 and 0.005 < g[a + 2] < 0.035:
                    lab = 0
                elif g[a + 1] < 0.005 or g[a + 2] < 0.005 or g[a + 2] > 0.03:
                    lab = 1
                else:
                    continue
                out.append((T[off + k[a + 1]], T[off + k[a]], lab, f"{B}/{pi}_{e}", task))
        off += len(f["task"])
    return out


def arr(evs):
    A = np.array([e[0] for e in evs]); P = np.array([e[1] for e in evs])
    return A, A - P, np.array([e[2] for e in evs]), np.array([e[3] for e in evs]), np.array([e[4] for e in evs])


def within_task_auc(s, y, tasks):
    num = den = 0.0
    for t in np.unique(tasks):
        k = tasks == t
        p, q = int(y[k].sum()), int((1 - y[k]).sum())
        if p and q:
            num += auc(s[k], y[k]) * p * q
            den += p * q
    return num / den


def boot(s, y, ep, rng, n=1000):
    eps = np.unique(ep)
    idx_of = {e: np.where(ep == e)[0] for e in eps}
    v = []
    for _ in range(n):
        idx = np.concatenate([idx_of[e] for e in rng.choice(eps, len(eps))])
        if 0 < y[idx].sum() < len(idx):
            v.append(auc(s[idx], y[idx]))
    return [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])]


Atr, Dtr, ytr, eptr, _ = arr(sum((load(B) for B in TRAIN), []))
Ate, Dte, yte, epte, tte = arr(sum((load(B) for B in TEST), []))
print(f"train {len(ytr)} events ({ytr.sum()} failed), test {len(yte)} ({yte.sum()} failed)")
eps = np.unique(eptr)
fold = dict(zip(np.random.default_rng(0).permutation(eps), np.arange(len(eps)) % 5))
fid = np.array([fold[e] for e in eptr])
rng = np.random.default_rng(0)


def run(cols, kind):
    Xtr = {"delta": Dtr[:, cols], "abs": Atr[:, cols], "both": np.hstack([Dtr[:, cols], Atr[:, cols]])}[kind]
    Xte = {"delta": Dte[:, cols], "abs": Ate[:, cols], "both": np.hstack([Dte[:, cols], Ate[:, cols]])}[kind]
    cv = np.zeros(len(ytr))
    for f in range(5):
        cv[fid == f] = score(Xtr[fid == f], *fit(Xtr[fid != f], ytr[fid != f].astype(float)))
    s = score(Xte, *fit(Xtr, ytr.astype(float)))
    return {"cv_auc": round(auc(cv, ytr), 3), "test_auc": round(auc(s, yte), 3), "test_ci95": boot(s, yte, epte, rng),
            "test_within_task_auc": round(within_task_auc(s, yte, tte), 3)}


res = {"prefix": {}, "single": {}}
print(f"{'layers':>12s} {'cost':>5s} | " + " | ".join(f"{k:^30s}" for k in ("delta", "abs", "both")))
print(f"{'':>12s} {'':>5s} | " + " | ".join(f"{'cv':>5s} {'test':>5s} {'CI':>12s} {'wtask':>5s}" for _ in range(3)))
for k in range(1, NL + 1):
    cols = np.arange(k * NH)
    r = {kind: run(cols, kind) for kind in ("delta", "abs", "both")}
    res["prefix"][k] = r
    print(f"{'0..' + str(k - 1):>12s} {k / NL:5.0%} | " + " | ".join(
        f"{r[x]['cv_auc']:5.3f} {r[x]['test_auc']:5.3f} {str(r[x]['test_ci95']):>12s} {r[x]['test_within_task_auc']:5.3f}"
        for x in r), flush=True)
print("single layer (both):")
for l in range(NL):
    r = run(np.arange(l * NH, (l + 1) * NH), "both")
    res["single"][l] = r
    print(f"  layer {l:2d}: cv {r['cv_auc']:.3f} test {r['test_auc']:.3f} {r['test_ci95']} wtask {r['test_within_task_auc']:.3f}")
json.dump(res, open(f"{E}/layer_prefix_risk.json", "w"), indent=1)
