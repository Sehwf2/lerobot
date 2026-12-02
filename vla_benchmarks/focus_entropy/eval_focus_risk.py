"""Frozen evaluation of the grasp-failure risk score (train_focus_risk.py) on a new run.

The weights, standardization and feature definition come unchanged from <model.json>; events are detected exactly as
in training. Reports AUC (failed vs held grasp) with a bootstrap 95% CI over episodes, per-task AUCs where both event
types occur, the catch / false-alarm trade-off on the new data, and the same AUC for two baselines with no learned
weights: mean change over all heads, and the 3 t2i heads fixed in stage 1 (L7 h4, L6 h2, L3 h4, absolute value).
usage: python eval_focus_risk.py <model.json> <run dir>
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_focus_risk import auc, events  # noqa: E402  (same event / feature definition)

MODEL, RUN = sys.argv[1], sys.argv[2]
m = json.load(open(MODEL))["model"]
X, y, ep, tasks = events(RUN)
s = ((X - np.array(m["mu"])) / np.array(m["sd"])) @ np.array(m["w"]) + m["b"]
rng = np.random.default_rng(0)


def ci(score):
    eps = np.unique(ep)
    v = []
    for _ in range(2000):
        pick = rng.choice(eps, len(eps))
        idx = np.concatenate([np.where(ep == e)[0] for e in pick])
        if 0 < y[idx].sum() < len(idx):
            v.append(auc(score[idx], y[idx]))
    return [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]


res = {"run": RUN, "events": int(len(y)), "failed": int(y.sum()), "held": int((1 - y).sum()),
       "episodes": int(len(np.unique(ep))),
       "frozen_model_auc": round(auc(s, y), 3), "ci95": ci(s),
       "baseline_mean_delta_all_heads_auc": round(auc(X.mean(1), y), 3)}
per = {}
for t in np.unique(tasks):
    k = tasks == t
    if 0 < y[k].sum() < k.sum():
        per[t] = {"auc": round(auc(s[k], y[k]), 3), "failed": int(y[k].sum()), "held": int((1 - y[k]).sum())}
res["per_task"] = per
ops = {}
for recall in (0.5, 0.7, 0.9):
    thr = np.quantile(s[y == 1], 1 - recall)
    ops[f"catch_{int(recall * 100)}pct"] = {"false_alarm_on_held": round(float(np.mean(s[y == 0] >= thr)), 3)}
res["operating_points"] = ops
json.dump(res, open(os.path.join(RUN, "eval_focus_risk.json"), "w"), indent=1)
print(json.dumps(res, indent=1))
