"""Idea: combine the VLM attention-entropy and the action-expert attention-entropy pre-grasp failure signals.

Grasp chunks = the labelled frames of exp_action_entropy.py (gripper open now, closed at the next inference; failed /
held as lead_time_risk.py), on robocasa_confirm3000 (test) and robocasa_atomic_seen + robocasa_mixed20 (train).
Signals, all from the inference that produces the grasp chunk (before the grasp):
  vlm   L2 logistic regression (train_focus_risk.fit) on the VLM t2i entropy, 'both' = [T[a] - T[a-1], T[a]] (288
        values, lead 0 of lead_time_risk.py). Train sets: 5-fold episode-grouped CV score; test: trained on all train.
  act13 / act17   chunk-mean action->action entropy of expert layer 13 / 17 (fixed in exp_action_entropy_validate.py,
        no fitting, failed > held)
Combinations:
  rank_sum   mean of the within-dataset ranks of vlm, act13, act17 (no weights fitted at all)
  rank_vlm17 mean of the ranks of vlm and act17
  logit      L2 logistic regression on [vlm, act13, act17] z-scored per dataset, fitted on the train sets (vlm = CV score)
Report per dataset AUC [95 % bootstrap CI] / within-task AUC, and the correlation between the VLM and action signals.
usage: python combine_pregrasp.py   (CPU)
"""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_focus_risk import auc, fit, score  # noqa: E402

E = "eval_logs/focus_entropy"
TEST, TRAIN = "robocasa_confirm3000", ["robocasa_atomic_seen", "robocasa_mixed20"]
rng = np.random.default_rng(0)


def load(name):
    B = f"{E}/{name}"
    d = np.load(f"{B}/exp_action_entropy/rows.npz")
    s1 = np.load(f"{B}/stage1.npz", allow_pickle=True)
    C, M = list(s1["conds"]), list(s1["metrics"])
    T = s1["R"][:, C.index("orig"), M.index("t2i_H")].reshape(len(s1["R"]), -1)
    parts = sorted(glob.glob(f"{B}/part*"))
    off = np.cumsum([0] + [len(np.load(f"{p}/frames.npz")["task"]) for p in parts])
    epi = [np.load(f"{p}/frames.npz")["episode"] for p in parts]
    X, ep, keep = [], [], []
    for n in np.where(d["label"] >= 0)[0]:
        pi, i = int(d["part"][n]), int(d["i"][n])
        if i == 0 or epi[pi][i - 1] != epi[pi][i]:
            continue                                    # no previous inference in the episode -> no delta
        a = T[off[pi] + i]
        X.append(np.concatenate([a - T[off[pi] + i - 1], a]))
        ep.append(f"{name}/{pi}_{epi[pi][i]}")
        keep.append(n)
    ent = d["ent"].mean(1)[keep, -1].mean(-1)           # (n, layers) chunk-mean, last denoising step
    return {"X": np.array(X), "ep": np.array(ep), "y": d["label"][keep] == 1, "task": d["task"][keep],
            "act13": ent[:, 13], "act17": ent[:, 17], "ds": name}


def stats(s, y, task):
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(auc(s[i], y[i]))
    num = den = 0.0
    for t in np.unique(task):
        m = task == t
        p, q = int(y[m].sum()), int((~y[m]).sum())
        if p and q:
            num += auc(s[m], y[m]) * p * q
            den += p * q
    return auc(s, y), np.percentile(bs, [2.5, 97.5]), num / den


def rnk(x):
    return np.argsort(np.argsort(x)) / (len(x) - 1)


def zs(x):
    return (x - x.mean()) / (x.std() + 1e-9)


D = {n: load(n) for n in [TEST] + TRAIN}
for n, x in D.items():
    print(f"{n}: {len(x['y'])} grasp chunks ({x['y'].sum()} failed)")
# VLM score: CV within the pooled train sets, fit-on-train for the test set
Xtr = np.concatenate([D[n]["X"] for n in TRAIN]); ytr = np.concatenate([D[n]["y"] for n in TRAIN]).astype(float)
eptr = np.concatenate([D[n]["ep"] for n in TRAIN])
eps = np.unique(eptr)
fold = dict(zip(np.random.default_rng(0).permutation(eps), np.arange(len(eps)) % 5))
fid = np.array([fold[e] for e in eptr])
cv = np.zeros(len(ytr))
for f in range(5):
    cv[fid == f] = score(Xtr[fid == f], *fit(Xtr[fid != f], ytr[fid != f]))
o = 0
for n in TRAIN:
    D[n]["vlm"] = cv[o:o + len(D[n]["y"])]
    o += len(D[n]["y"])
D[TEST]["vlm"] = score(D[TEST]["X"], *fit(Xtr, ytr))
for x in D.values():
    x["rank_sum"] = (rnk(x["vlm"]) + rnk(x["act13"]) + rnk(x["act17"])) / 3
    x["rank_vlm17"] = (rnk(x["vlm"]) + rnk(x["act17"])) / 2
    x["Z"] = np.stack([zs(x["vlm"]), zs(x["act13"]), zs(x["act17"])], 1)
w = fit(np.concatenate([D[n]["Z"] for n in TRAIN]), ytr)
print(f"logit weights (vlm, act13, act17): {np.round(w[2], 3).tolist()}")
for x in D.values():
    x["logit"] = score(x["Z"], *w)

res = {}
print("\nAUC [95% CI] / within-task   (train sets: vlm is a CV score, logit weights are in-sample there)")
for sig in ("vlm", "act13", "act17", "rank_vlm17", "rank_sum", "logit"):
    row = []
    for n, x in D.items():
        a, ci, wt = stats(x[sig], x["y"], x["task"])
        res[f"{sig}/{n}"] = {"auc": round(a, 3), "ci95": ci.round(2).tolist(), "within_task": round(wt, 3)}
        row.append(f"{n.replace('robocasa_', ''):12s} {a:.2f} [{ci[0]:.2f},{ci[1]:.2f}] / {wt:.2f}")
    print(f"  {sig:10s} " + " | ".join(row))
print("\nSpearman correlation between signals (are they independent?)")
for n, x in D.items():
    r = lambda a, b: np.corrcoef(rnk(a), rnk(b))[0, 1]
    print(f"  {n.replace('robocasa_', ''):12s} vlm~act13 {r(x['vlm'], x['act13']):+.2f}  vlm~act17 {r(x['vlm'], x['act17']):+.2f}  "
          f"act13~act17 {r(x['act13'], x['act17']):+.2f}")
json.dump(res, open(f"{E}/combine_pregrasp.json", "w"), indent=1)
