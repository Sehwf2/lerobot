"""Train (and freeze) the grasp-failure risk score from per-head attention-entropy changes of pi0.5's VLM.

Feature (chosen on robocasa_atomic_seen + robocasa_mixed20 by cross-dataset AUC: text->image 0.75 / 0.80, image->text
0.60 / 0.64, both 0.67 / 0.73): for the inference i-1 that produced the actions of a grasp, the change of the
instruction-query -> image-key attention entropy of every VLM (layer, head) since the previous inference i-2 of the
same episode (144 values; t2i_H of focus_stage1.py).
Events (gripper qpos, state dim 14 in the env order): failed grasp = closed below 0.005 at inference i and reopened above
0.03 at i+1; held grasp = just closed to 0.007-0.03 at i (open at i-1) and still 0.005-0.035 at i+1.
Model: L2-regularized logistic regression on z-scored features (l2 = 0.3, fixed in advance), trained on all events of
the given runs. Reports 5-fold episode-grouped CV AUC (honest estimate) and in-sample AUC (optimistic), and saves
weights + standardization + score quantiles to <out>.json for frozen evaluation on new data.
usage: python train_focus_risk.py <out.json> <run dir> [<run dir> ...]
"""

import glob
import json
import os
import sys

import numpy as np

L2 = 0.3


def events(B):
    d = np.load(os.path.join(B, "stage1.npz"), allow_pickle=True)
    R, C, M = d["R"], list(d["conds"]), list(d["metrics"])
    T = R[:, C.index("orig"), M.index("t2i_H")].reshape(len(R), -1)        # (N, 144), index = layer * 8 + head
    off, X, y, ep, tasks = 0, [], [], [], []
    for pi, p in enumerate(sorted(glob.glob(os.path.join(B, "part*")))):
        f = np.load(os.path.join(p, "frames.npz"))
        info = json.load(open(os.path.join(p, "eval_info.json")))
        s = [(t["task_group"], bool(x)) for t in info["per_task"] for x in t["metrics"]["successes"]]
        for e, (tn, _ok) in zip(list(dict.fromkeys(f["episode"].tolist())), s):
            k = np.where(f["episode"] == e)[0]
            g = f["state"][k, 14]
            for i in range(2, len(k) - 1):
                if g[i] < 0.005 and g[i + 1] > 0.03:
                    lab = 1
                elif 0.007 < g[i] < 0.03 and g[i - 1] > 0.03 and 0.005 < g[i + 1] < 0.035:
                    lab = 0
                else:
                    continue
                X.append(T[off + k[i - 1]] - T[off + k[i - 2]])
                y.append(lab)
                ep.append(f"{os.path.basename(B)}/{pi}_{e}")
                tasks.append(tn)
        off += len(f["task"])
    return np.array(X), np.array(y), np.array(ep), np.array(tasks)


def fit(X, y):
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    w, b = np.zeros(Z.shape[1]), 0.0
    for _ in range(4000):
        p = 1 / (1 + np.exp(-(Z @ w + b)))
        w -= 0.3 * (Z.T @ (p - y) / len(y) + L2 * w)
        b -= 0.3 * (p - y).mean()
    return mu, sd, w, b


def score(X, mu, sd, w, b):
    return ((X - mu) / sd) @ w + b


def auc(s, y):
    y = np.asarray(y, bool)
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def main():
    OUT, RUNS = sys.argv[1], sys.argv[2:]
    parts = [events(B) for B in RUNS]
    X = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts]).astype(float)
    ep = np.concatenate([p[2] for p in parts])
    tasks = np.concatenate([p[3] for p in parts])
    print(f"{len(y)} events ({int(y.sum())} failed grasps, {int((1 - y).sum())} held) from {len(np.unique(ep))} episodes")

    rng = np.random.default_rng(0)
    eps = np.unique(ep)
    fold = dict(zip(rng.permutation(eps), np.arange(len(eps)) % 5))
    cv = np.zeros(len(y))
    for k in range(5):
        te = np.array([fold[e] == k for e in ep])
        cv[te] = score(X[te], *fit(X[~te], y[~te]))
    mu, sd, w, b = fit(X, y)
    s_in = score(X, mu, sd, w, b)
    order = np.argsort(-np.abs(w))
    heads = [(int(j // 8), int(j % 8), round(float(w[j]), 4)) for j in order[:12]]
    # operating points on the CV scores: false-alarm rate on held grasps at a given catch rate of failed grasps
    ops = {}
    for recall in (0.5, 0.7, 0.9):
        thr = np.quantile(cv[y == 1], 1 - recall)
        ops[f"catch_{int(recall * 100)}pct"] = {"false_alarm_on_held": round(float(np.mean(cv[y == 0] >= thr)), 3)}
    res = {"feature": "delta t2i_H per (layer, head), inference i-1 minus i-2", "l2": L2, "runs": RUNS,
           "events": int(len(y)), "failed": int(y.sum()), "held": int((1 - y).sum()),
           "cv5_episode_auc": round(auc(cv, y), 3), "in_sample_auc": round(auc(s_in, y), 3),
           "cv_operating_points": ops, "top_heads(layer,head,weight)": heads,
           "n_positive_weights": int((w > 0).sum()), "n_negative_weights": int((w < 0).sum()),
           "per_task_events": {t: f"{int(y[tasks == t].sum())} fail / {int((tasks == t).sum() - y[tasks == t].sum())} held"
                               for t in np.unique(tasks)},
           "model": {"mu": mu.tolist(), "sd": sd.tolist(), "w": w.tolist(), "b": float(b), "index": "layer * 8 + head"}}
    json.dump(res, open(OUT, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "model"}, indent=1))


if __name__ == "__main__":
    main()
