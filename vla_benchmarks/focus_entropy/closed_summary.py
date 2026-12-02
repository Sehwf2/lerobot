"""Summarize the closed-loop arms of closed_focus.py run on the same seed / tasks.

Per arm: success rate (overall + per task, Wilson 95% CI), share of inferences with 10 steps, mean steps per inference
(NFE proxy for compute), and paired comparisons on identical (task, episode index) scenes: adaptive vs random,
adaptive vs always2, always10 vs always2 (discordant counts + exact two-sided sign test).
usage: python closed_summary.py <dir with <arm>/part*/{eval_info.json,focus_log.npz}>
"""

import glob
import json
import math
import os
import sys
from math import comb

import numpy as np

ROOT = sys.argv[1]
arms = sorted(d for d in os.listdir(ROOT) if os.path.isdir(os.path.join(ROOT, d)))
R = {}
for a in arms:
    res, steps = {}, []
    for p in sorted(glob.glob(os.path.join(ROOT, a, "part*"))):
        f = os.path.join(p, "eval_info.json")
        if os.path.exists(f):
            for t in json.load(open(f))["per_task"]:
                for i, s in enumerate(t["metrics"]["successes"]):
                    res[(t["task_group"], i)] = bool(s)
        lf = os.path.join(p, "focus_log.npz")
        if os.path.exists(lf):
            steps += np.load(lf)["steps"].tolist()
    R[a] = (res, np.array(steps))


def wilson(k, n):
    if n == 0:
        return (float("nan"),) * 2
    p, z = k / n, 1.96
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return round(100 * (c - h), 1), round(100 * (c + h), 1)


out = {}
for a, (res, st) in R.items():
    k, n = sum(res.values()), len(res)
    tasks = sorted({t for t, _ in res})
    out[a] = {"success": f"{k}/{n}", "sr_pct": round(100 * k / max(n, 1), 1), "ci95": wilson(k, n),
              "frac_10step": round(float(np.mean(st >= 10)), 3) if len(st) else None,
              "mean_steps": round(float(st.mean()), 2) if len(st) else None,
              "per_task": {t: f"{sum(v for (tt, _), v in res.items() if tt == t)}/{sum(1 for (tt, _) in res if tt == t)}"
                           for t in tasks}}
pairs = {}
for x, y in (("adaptive", "random"), ("adaptive", "always2"), ("always10", "always2"), ("always10", "adaptive")):
    if x in R and y in R:
        keys = sorted(set(R[x][0]) & set(R[y][0]))
        b = sum(R[x][0][k] and not R[y][0][k] for k in keys)
        c = sum(R[y][0][k] and not R[x][0][k] for k in keys)
        m = b + c
        p = min(1.0, 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m) if m else 1.0
        pairs[f"{x} vs {y}"] = {"scenes": len(keys), f"only_{x}": b, f"only_{y}": c, "sign_test_p": round(p, 4)}
out["paired"] = pairs
json.dump(out, open(os.path.join(ROOT, "closed_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
