"""Replication of the pre-grasp failure signals found by exp_action_entropy_summary.py on robocasa_confirm3000.

Fixed in advance (picked on confirm3000, the best of 18 layers x 2 signals): chunk-mean mass_a2a layer 11,
ent_a2a layer 13, ent_a2a layer 17 (last denoising step, mean over the 4 noises), failed > held. Checked here, with
no re-selection, on robocasa_atomic_seen and robocasa_mixed20 (exp_action_entropy.py rows): AUC with 95 % bootstrap
CI over frames, within-task AUC, pooled over both. Also the per-layer AUC profile of each dataset and its
correlation with confirm3000's profile (does the same layer pattern come back?).
usage: python exp_action_entropy_validate.py
"""

import json

import numpy as np

E = "eval_logs/focus_entropy"
SETS = {"confirm3000 (selection)": f"{E}/robocasa_confirm3000", "atomic_seen": f"{E}/robocasa_atomic_seen",
        "mixed20": f"{E}/robocasa_mixed20"}
FIXED = [("mass", 11), ("ent", 13), ("ent", 17)]
rng = np.random.default_rng(0)


def auc(s, y):
    y = np.asarray(y, bool)
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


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
    return auc(s, y), np.percentile(bs, [2.5, 97.5]), (num / den if den else float("nan"))


D = {}
for name, B in SETS.items():
    d = np.load(f"{B}/exp_action_entropy/rows.npz")
    k = d["label"] >= 0
    D[name] = {"ent": d["ent"].mean(1)[k, -1].mean(-1), "mass": d["mass"].mean(1)[k, -1].mean(-1),   # (n, layers)
               "spread": d["chunks"][k][..., 5:8].std(1).mean((-1, -2)),
               "y": d["label"][k] == 1, "task": d["task"][k]}
    print(f"{name}: {k.sum()} labelled grasp chunks ({D[name]['y'].sum()} failed, {(~D[name]['y']).sum()} held)")
res = {}
print("\nfixed signals (no re-selection): AUC [95% CI] / within-task")
for sig, l in FIXED:
    row = []
    for name, x in D.items():
        a, ci, w = stats(x[sig][:, l], x["y"], x["task"])
        res[f"{sig}_L{l}/{name}"] = {"auc": round(a, 3), "ci95": ci.round(2).tolist(), "within_task": round(w, 3)}
        row.append(f"{name.split(' ')[0]} {a:.2f} [{ci[0]:.2f},{ci[1]:.2f}] / {w:.2f}")
    new = [n for n in D if "selection" not in n]
    s = np.concatenate([D[n][sig][:, l] for n in new]); y = np.concatenate([D[n]["y"] for n in new])
    t = np.concatenate([[f"{n}:{tt}" for tt in D[n]["task"]] for n in new])
    a, ci, w = stats(s, y, t)       # pooled AUC mixes dataset scales; within-task (per dataset and task) is the fair one
    res[f"{sig}_L{l}/new_pooled"] = {"auc": round(a, 3), "ci95": ci.round(2).tolist(), "within_task": round(w, 3)}
    print(f"  {sig} L{l:2d}: " + " | ".join(row) + f" | new pooled {a:.2f} [{ci[0]:.2f},{ci[1]:.2f}] / {w:.2f}")
print("\nper-layer AUC profiles and their correlation with confirm3000's")
for sig in ("ent", "mass"):
    prof = {n: np.array([auc(x[sig][:, l], x["y"]) for l in range(x[sig].shape[1])]) for n, x in D.items()}
    ref = prof["confirm3000 (selection)"]
    for n, p in prof.items():
        r = np.corrcoef(ref, p)[0, 1]
        res[f"profile_{sig}/{n}"] = p.round(3).tolist()
        print(f"  {sig:4s} {n.split(' ')[0]:12s} r={r:+.2f}  " + " ".join(f"{v:.2f}" for v in p))
for n, x in D.items():
    a, ci, w = stats(x["spread"], x["y"], x["task"])
    print(f"  noise spread pos {n.split(' ')[0]:12s} {a:.2f} [{ci[0]:.2f},{ci[1]:.2f}] / {w:.2f}")
json.dump(res, open(f"{E}/exp_action_entropy_validate.json", "w"), indent=1)
