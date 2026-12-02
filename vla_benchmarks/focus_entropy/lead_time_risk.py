"""Idea 1: can the VLM attention entropy warn BEFORE a grasp? Same features as train_focus_risk.py, moved earlier.

Grasp events per episode (gripper qpos, state dim 14, env order), anchored at the closing chunk a: the inference whose
executed chunk closed the gripper (g[a] > 0.03 and g[a+1] <= 0.03).
  held   the gripper stays 0.005-0.035 at a+1 and a+2 (something in the hand)
  failed it is < 0.005 (closed empty) at a+1 or a+2, or reopens > 0.03 at a+2
Feature at lead L (L = 0: the inference that produced the closing chunk; L = 1, 2, 3: that many inferences earlier,
i.e. before the grasp chunk exists): delta = T[a-L] - T[a-L-1] (144 heads, t2i normalized entropy, as trained),
plus 'abs' = T[a-L] and 'both' = [delta, abs]. For comparison 'after' (L = -1) uses T[a+1] - T[a], i.e. the inference
that already sees the grasp result (close to what the frozen model learned).
Training on robocasa_atomic_seen + robocasa_mixed20 (L2 logistic regression as train_focus_risk.fit), testing frozen on
robocasa_confirm3000; also 5-fold episode-grouped CV on the training runs. AUC with 95 % bootstrap CI over episodes.
A within-task AUC (failed vs held of the same task, pooled by rank) is also reported, so task identity alone can't
produce the number.
usage: python lead_time_risk.py   (CPU, existing stage1.npz / frames.npz only)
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
LEADS = [-1, 0, 1, 2, 3]


def load(B):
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
                out.append({"T": T[off + k], "a": a, "y": lab, "ep": f"{B}/{pi}_{e}", "task": task})
        off += len(f["task"])
    return out


def feats(evs, L, kind):
    X, keep = [], []
    for n, ev in enumerate(evs):
        T, a = ev["T"], ev["a"]
        i = a - L
        if i - 1 < 0 or i >= len(T):
            continue
        d, ab = T[i] - T[i - 1], T[i]
        X.append({"delta": d, "abs": ab, "both": np.concatenate([d, ab])}[kind])
        keep.append(n)
    return np.array(X), keep


def within_task_auc(s, y, tasks):
    num = den = 0.0
    for t in np.unique(tasks):
        k = tasks == t
        p, q = int(y[k].sum()), int((1 - y[k]).sum())
        if p and q:
            num += auc(s[k], y[k]) * p * q
            den += p * q
    return num / den if den else float("nan")


def boot(s, y, ep, rng, n=2000):
    eps = np.unique(ep)
    idx_of = {e: np.where(ep == e)[0] for e in eps}
    v = []
    for _ in range(n):
        idx = np.concatenate([idx_of[e] for e in rng.choice(eps, len(eps))])
        if 0 < y[idx].sum() < len(idx):
            v.append(auc(s[idx], y[idx]))
    return [round(float(x), 2) for x in np.percentile(v, [2.5, 97.5])]


tr = sum((load(B) for B in TRAIN), [])
te = sum((load(B) for B in TEST), [])
for name, evs in (("train", tr), ("test", te)):
    y = np.array([e["y"] for e in evs])
    print(f"{name}: {len(y)} grasp events ({y.sum()} failed, {(1 - y).sum()} held), {len({e['ep'] for e in evs})} episodes")
rng = np.random.default_rng(0)
res = {}
print(f"{'lead':>9s} {'feature':6s} | {'CV auc':>6s} | {'test auc':>8s} {'95% CI':>13s} {'within-task':>11s} {'n':>4s}")
for L in LEADS:
    for kind in ("delta", "abs", "both"):
        Xtr, ktr = feats(tr, L, kind)
        Xte, kte = feats(te, L, kind)
        ytr = np.array([tr[n]["y"] for n in ktr]).astype(float)
        eptr = np.array([tr[n]["ep"] for n in ktr])
        yte = np.array([te[n]["y"] for n in kte])
        epte = np.array([te[n]["ep"] for n in kte])
        tte = np.array([te[n]["task"] for n in kte])
        eps = np.unique(eptr)
        fold = dict(zip(np.random.default_rng(0).permutation(eps), np.arange(len(eps)) % 5))
        cv = np.zeros(len(ytr))
        for f in range(5):
            m = np.array([fold[e] == f for e in eptr])
            cv[m] = score(Xtr[m], *fit(Xtr[~m], ytr[~m]))
        s = score(Xte, *fit(Xtr, ytr))
        r = {"cv_auc": round(auc(cv, ytr), 3), "test_auc": round(auc(s, yte), 3), "test_ci95": boot(s, yte, epte, rng),
             "test_within_task_auc": round(within_task_auc(s, yte, tte), 3), "n_train": len(ytr), "n_test": len(yte)}
        res[f"lead{L}_{kind}"] = r
        lab = "after(-1)" if L < 0 else f"{L}"
        print(f"{lab:>9s} {kind:6s} | {r['cv_auc']:6.3f} | {r['test_auc']:8.3f} {str(r['test_ci95']):>13s} "
              f"{r['test_within_task_auc']:11.3f} {len(yte):4d}", flush=True)
json.dump(res, open(f"{E}/lead_time_risk.json", "w"), indent=1)
