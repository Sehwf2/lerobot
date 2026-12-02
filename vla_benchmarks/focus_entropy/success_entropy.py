"""Pre-specified test: is the image->instruction attention entropy of fixed VLM heads lower in failed episodes?

Exploratory result (robocasa_atomic_seen, 90 episodes): the 5 heads selected in stage 1 for instruction-mismatch
sensitivity (L5 h4, L5 h3, L5 h5, L5 h6, L6 h0; chosen without outcome labels) had LOWER entropy in failed episodes
(task-demeaned episode AUC 0.30, 95% CI 0.14-0.46). This script repeats the identical analysis on new episodes.
Primary: AUC(failure | episode-mean of the 5-head signal), task-demeaned, tasks with both outcomes only; bootstrap CI over
episodes. AUC < 0.5 = lower entropy in failures (replication); AUC > 0.5 = higher entropy in failures (the original
hypothesis). Secondary (descriptive): all-heads mean, the t2i heads, per-phase AUCs, first-inference AUC.
Input: <dir>/stage1.npz (FOCUS_CONDS=orig run of focus_stage1.py), <dir>/part*/eval_info.json, <dir>/part*/frames.npz
usage: python success_entropy.py <dir>
"""

import glob
import json
import os
import sys

import numpy as np

B = sys.argv[1]
HEADS = [(5, 4), (5, 3), (5, 5), (5, 6), (6, 0)]
T2I_HEADS = [(7, 4), (6, 2), (3, 4)]
d = np.load(os.path.join(B, "stage1.npz"), allow_pickle=True)
R, C, M = d["R"], list(d["conds"]), list(d["metrics"])
fr, ep, task, step = d["frames"], d["episode"], np.array(d["task"]), d["step"]
parts = sorted(glob.glob(os.path.join(B, "part*")))
sizes = [len(np.load(os.path.join(p, "frames.npz"))["task"]) for p in parts]
bounds = np.cumsum([0] + sizes)
part = np.searchsorted(bounds, fr, side="right") - 1
succ = np.zeros(len(fr), bool)
E = np.empty(len(fr), object)
for pi, p in enumerate(parts):
    info = json.load(open(os.path.join(p, "eval_info.json")))
    s = [bool(x) for t in info["per_task"] for x in t["metrics"]["successes"]]
    m = part == pi
    order = list(dict.fromkeys(ep[m].tolist()))
    assert len(order) == len(s), (p, len(order), len(s))
    for e, ok in zip(order, s):
        k = m & (ep == e)
        succ[k], E[k] = ok, f"{pi}_{e}"
E = E.astype(str)
oi = C.index("orig")
sig = {"sel5_i2t": np.mean([R[:, oi, M.index("i2t_instr_H"), l, h] for l, h in HEADS], 0),
       "allheads_i2t": np.nanmean(R[:, oi, M.index("i2t_instr_H")], (1, 2)),
       "t2i_sel3": np.mean([R[:, oi, M.index("t2i_H"), l, h] for l, h in T2I_HEADS], 0)}
rng = np.random.default_rng(0)


def auc(score, y):
    y = np.asarray(y, bool)
    r = np.argsort(np.argsort(score)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def demean(x):
    out = x.copy()
    for t in np.unique(task):
        out[task == t] -= x[task == t].mean()
    return out


eps = np.unique(E)
y_ep = np.array([succ[E == e][0] for e in eps])
t_ep = np.array([task[E == e][0] for e in eps])
mixed = [t for t in np.unique(t_ep) if 0 < y_ep[t_ep == t].sum() < (t_ep == t).sum()]
keep = np.isin(t_ep, mixed)
rel = np.zeros(len(fr))
for e in eps:
    k = np.where(E == e)[0]
    rel[k] = np.arange(len(k)) / max(len(k) - 1, 1)
res = {"episodes": int(len(eps)), "successes": int(y_ep.sum()), "inferences": int(len(fr)),
       "tasks_with_both_outcomes": mixed, "episodes_used": int(keep.sum()),
       "per_task_sr": {t: f"{int(y_ep[t_ep == t].sum())}/{int((t_ep == t).sum())}" for t in np.unique(t_ep)}}
for name, x in sig.items():
    xd = demean(x)
    ep_dm = np.array([xd[E == e].mean() for e in eps])
    a = auc(ep_dm[keep], ~y_ep[keep])
    boots = []
    ke = np.where(keep)[0]
    for _ in range(2000):
        pick = rng.choice(ke, len(ke))
        yy = ~y_ep[pick]
        if yy.all() or (~yy).all():
            continue
        boots.append(auc(ep_dm[pick], yy))
    ph = {}
    km = np.isin(task, mixed)
    for lo, hi, nm in ((0, 0.01, "first"), (0, 0.34, "early"), (0.34, 0.67, "middle"), (0.67, 1.01, "late")):
        k = (rel >= lo) & (rel < hi) & km
        ph[nm] = round(auc(xd[k], ~succ[k]), 3)
    res[name] = {"episode_auc_fail": round(a, 3), "ci95": [round(float(v), 3) for v in np.percentile(boots, [2.5, 97.5])],
                 "phase_auc_fail": ph, "mean_success": round(float(x[succ & km].mean()), 4),
                 "mean_failure": round(float(x[~succ & km].mean()), 4)}
json.dump(res, open(os.path.join(B, "success_entropy.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
