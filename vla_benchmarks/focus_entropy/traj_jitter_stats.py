"""Paper statistics: is the executed-trajectory jitter of 10-step sampling associated with (and does it account for) its
lower success rate?  Observational analysis of the closed_traj.py logs (seed 4000, 100 paired scenes x 2 arms).

Early jitter J: accel/speed of the end-effector path (|second difference| / |first difference|, mean over steps) over
the first EARLY env steps (2 chunks), and never later than 20 steps before the episode ends; episodes with < 40 usable
steps are dropped. Using only the start limits reverse causation (a failing episode wandering longer and jittering more
because it is failing). J is z-scored within task (pooled over arms) so task identity does not drive the association.
  1. paired arm difference in J (median ratio, sign test, bootstrap CI)
  2. within-arm, within-task AUC of J for failure (does more jitter go with failure even without changing the arm?)
  3. logistic regression with task fixed effects: success ~ arm  vs  success ~ arm + zJ; odds ratios, and the share
     of the arm effect (log-odds) that disappears when J is added (a rough mediation estimate)
  4. dose-response: success rate per quartile of zJ (both arms pooled), and per arm
  5. task level: per task, 10-step / 2-step jitter ratio vs success difference
All CIs: bootstrap over scenes (both arms of a scene resampled together), 2000 draws.
usage: python traj_jitter_stats.py  (numpy only)
"""

import json
from math import comb

import numpy as np

E = "eval_logs/focus_entropy/traj_seed4000"
EARLY = 100
rng = np.random.default_rng(0)


def rows(arm):
    d = np.load(f"{E}/{arm}/traj.npz")
    info = json.load(open(f"{E}/{arm}/eval_info.json"))
    order = [(t["task_group"], i, bool(x)) for t in info["per_task"] for i, x in enumerate(t["metrics"]["successes"])]
    out = {}
    for n, e in enumerate(np.unique(d["episode"])):
        p = d["state"][d["episode"] == e, 7:10].astype(np.float64) * 1000
        end = min(EARLY, len(p) - 20)
        if end < 40:
            continue
        v = np.linalg.norm(np.diff(p[:end], axis=0), axis=1)
        a = np.linalg.norm(np.diff(p[:end], 2, axis=0), axis=1)
        task, i, ok = order[n]
        out[(task, i)] = {"ok": ok, "J": a.mean() / max(v.mean(), 1e-9)}
    return out


R2, R10 = rows("s2_01"), rows("uni10")
keys = sorted(set(R2) & set(R10))
tasks = np.array([k[0] for k in keys])
J2 = np.array([R2[k]["J"] for k in keys]); J10 = np.array([R10[k]["J"] for k in keys])
y2 = np.array([R2[k]["ok"] for k in keys]); y10 = np.array([R10[k]["ok"] for k in keys])
res = {"scenes": len(keys), "early_steps": EARLY}
print(f"{len(keys)} paired scenes (early window {EARLY} steps)")


def boot(fn, n=2000):
    v = []
    for _ in range(n):
        i = rng.integers(0, len(keys), len(keys))
        try:
            x = fn(i)
        except (np.linalg.LinAlgError, ZeroDivisionError, ValueError):
            continue
        if np.isfinite(x):
            v.append(x)
    return [round(float(x), 3) for x in np.percentile(v, [2.5, 97.5])]


# 1. paired jitter difference
r = J10 / J2
m = int((r > 1).sum()); nn = len(r)
p_sign = min(1, 2 * sum(comb(nn, k) for k in range(min(m, nn - m) + 1)) / 2 ** nn)
res["1_paired_jitter"] = {"median_2step": round(float(np.median(J2)), 4), "median_10step": round(float(np.median(J10)), 4),
                          "median_ratio": round(float(np.median(r)), 3), "ci95": boot(lambda i: np.median(J10[i] / J2[i])),
                          "share_10_larger": round(m / nn, 3), "sign_test_p": float(f"{p_sign:.2e}")}
print("1.", res["1_paired_jitter"])

# pooled long format, z within task
T = np.concatenate([tasks, tasks]); J = np.concatenate([J2, J10]); Y = np.concatenate([y2, y10]).astype(float)
ARM = np.concatenate([np.zeros(len(keys)), np.ones(len(keys))]); SC = np.concatenate([np.arange(len(keys))] * 2)
lJ = np.log(J)
Z = np.zeros_like(lJ)
for t in np.unique(T):
    k = T == t
    Z[k] = (lJ[k] - lJ[k].mean()) / (lJ[k].std() + 1e-9)


def auc(s, y):
    y = np.asarray(y, bool)
    if y.all() or (~y).all():
        return np.nan
    rr = np.argsort(np.argsort(s)) + 1
    return (rr[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum())


def within_auc(s, fail, strata):
    num = den = 0.0
    for g in np.unique(strata):
        k = strata == g
        p, q = fail[k].sum(), (~fail[k]).sum()
        if p and q:
            num += auc(s[k], fail[k]) * p * q
            den += p * q
    return num / den


# 2. within-arm, within-task AUC (higher J -> failure)
res["2_within_auc"] = {}
for name, msk in (("2step", ARM == 0), ("10step", ARM == 1), ("both (strata = task x arm)", np.ones_like(ARM, bool))):
    strata = np.array([f"{t}|{a}" for t, a in zip(T, ARM)])[msk]
    a = within_auc(J[msk], Y[msk] == 0, strata)

    def f(i, msk=msk):
        idx = np.concatenate([i, i + len(keys)])
        idx = idx[msk[idx]]
        st = np.array([f"{t}|{a_}" for t, a_ in zip(T[idx], ARM[idx])])
        return within_auc(J[idx], Y[idx] == 0, st)
    res["2_within_auc"][name] = {"auc": round(float(a), 3), "ci95": boot(f)}
print("2.", res["2_within_auc"])


# 3. logistic regression with task fixed effects (IRLS, tiny ridge for separation)
def logit(X, y, l2=1e-3):
    w = np.zeros(X.shape[1])
    for _ in range(100):
        p = 1 / (1 + np.exp(-X @ w))
        Wd = p * (1 - p) + 1e-9
        H = X.T @ (X * Wd[:, None]) + l2 * np.eye(X.shape[1])
        g = X.T @ (y - p) - l2 * w
        step = np.linalg.solve(H, g)
        w += step
        if np.abs(step).max() < 1e-8:
            break
    return w


TT = np.unique(T)
FE = (T[:, None] == TT[None, :]).astype(float)                         # task dummies (no global intercept)


def fit_both(idx):
    X1 = np.column_stack([FE[idx], ARM[idx]])
    X2 = np.column_stack([FE[idx], ARM[idx], Z[idx]])
    w1, w2 = logit(X1, Y[idx]), logit(X2, Y[idx])
    return w1[-1], w2[-2], w2[-1]


b_arm1, b_arm2, b_z = fit_both(np.arange(len(Y)))
idx_of = lambda i: np.concatenate([i, i + len(keys)])
res["3_logistic"] = {
    "OR_10step_vs_2step (task FE)": round(float(np.exp(b_arm1)), 3),
    "ci95": [round(float(np.exp(x)), 3) for x in boot(lambda i: fit_both(idx_of(i))[0])],
    "OR_10step_after_adding_jitter": round(float(np.exp(b_arm2)), 3),
    "ci95_after": [round(float(np.exp(x)), 3) for x in boot(lambda i: fit_both(idx_of(i))[1])],
    "OR_per_1sd_jitter": round(float(np.exp(b_z)), 3),
    "ci95_jitter": [round(float(np.exp(x)), 3) for x in boot(lambda i: fit_both(idx_of(i))[2])],
    "share_of_arm_effect_explained": round(float(1 - b_arm2 / b_arm1), 3),
    "ci95_share": boot(lambda i: (lambda a: 1 - a[1] / a[0])(fit_both(idx_of(i)))),
}
print("3.", res["3_logistic"])

# 4. dose-response by quartile of z(jitter)
q = np.quantile(Z, [0.25, 0.5, 0.75])
bins = np.digitize(Z, q)
res["4_quartiles"] = []
for b in range(4):
    k = bins == b
    res["4_quartiles"].append({"quartile": b + 1, "n": int(k.sum()), "success": round(float(Y[k].mean()), 3),
                               "share_10step": round(float(ARM[k].mean()), 3),
                               "success_2step": round(float(Y[k & (ARM == 0)].mean()), 3) if (k & (ARM == 0)).any() else None,
                               "success_10step": round(float(Y[k & (ARM == 1)].mean()), 3) if (k & (ARM == 1)).any() else None})
print("4.", res["4_quartiles"])

# 5. task level
res["5_tasks"] = []
for t in TT:
    k = tasks == t
    res["5_tasks"].append({"task": t, "jitter_ratio_median": round(float(np.median(J10[k] / J2[k])), 3),
                           "sr_2step": int(y2[k].sum()), "sr_10step": int(y10[k].sum()), "n": int(k.sum())})
jr = np.array([x["jitter_ratio_median"] for x in res["5_tasks"]]); dsr = np.array([x["sr_2step"] - x["sr_10step"] for x in res["5_tasks"]])
res["5_task_corr"] = round(float(np.corrcoef(jr, dsr)[0, 1]), 3)
print("5.", res["5_tasks"], "corr", res["5_task_corr"])
json.dump(res, open(f"{E}/jitter_stats.json", "w"), indent=1)
