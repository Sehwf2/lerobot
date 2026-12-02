"""Executed-trajectory smoothness of 2-step ([1, .1, 0]) vs 10-step closed loops (closed_traj.py logs, seed 4000).

Per episode (log episode e = task (e-1)//10, episode (e-1)%10 of eval_info's task order; same scenes in both arms):
end-effector position p_t (state 7:10, relative to the mobile base, metres, one value per env step at 20 Hz).
  speed      mean |p_{t+1} - p_t|                              (mm / step)
  accel      mean |p_{t+1} - 2 p_t + p_{t-1}|                  (mm / step^2, back-and-forth wobble)
  jerk       mean |third difference|                           (mm / step^3)
  accel/speed  accel normalised by speed (wobble per unit of motion, so faster arms aren't penalised)
  boundary   mean |accel| at the first step of a new chunk / mean |accel| inside chunks (chunk-switch jumps)
  act_jit    mean |a_{t+1} - a_t| of the commanded ee_pos actions
Paired over scenes: median of the 10-step / 2-step ratio and the share of scenes where 10-step is larger.
Writes eval_logs/focus_entropy/traj_seed4000/summary.json, the viewer data (viewer_adaptive_steps/traj/data.json) and
a static figure traj_examples.png (3 scenes, x / y / z over time).
usage: python traj_analyze.py   (needs matplotlib; run with the RoboCasa venv)
"""

import json
from math import comb

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

E = "eval_logs/focus_entropy/traj_seed4000"
VIEW = "eval_logs/focus_entropy/viewer_adaptive_steps/traj"
ARMS = {"s2_01": "2-step [1, 0.1, 0]", "uni10": "10-step (uniform)"}


def load(arm):
    d = np.load(f"{E}/{arm}/traj.npz")
    info = json.load(open(f"{E}/{arm}/eval_info.json"))
    order = [(t["task_group"], i, bool(x)) for t in info["per_task"] for i, x in enumerate(t["metrics"]["successes"])]
    eps = {}
    for n, e in enumerate(np.unique(d["episode"])):
        k = d["episode"] == e
        task, i, ok = order[n]
        p = d["state"][k, 7:10].astype(np.float64) * 1000                      # mm
        v = np.diff(p, axis=0)
        a = np.diff(p, 2, axis=0)
        j = np.diff(p, 3, axis=0)
        nc = d["new_chunk"][k]
        an = np.linalg.norm(a, axis=1)
        bnd = nc[1:-1]                                                          # accel index t <-> step t+1
        act = d["action"][k, 5:8]
        eps[(task, i)] = {"ok": ok, "p": p, "nc": np.where(nc)[0], "grip": d["state"][k, 14],
                          "speed": np.linalg.norm(v, axis=1).mean(), "accel": an.mean(),
                          "jerk": np.linalg.norm(j, axis=1).mean(),
                          "boundary": an[bnd].mean() / max(an[~bnd].mean(), 1e-9) if bnd.any() else np.nan,
                          "act_jit": np.abs(np.diff(act, axis=0)).sum(1).mean()}
        eps[(task, i)]["accel/speed"] = eps[(task, i)]["accel"] / max(eps[(task, i)]["speed"], 1e-9)
    return eps


D = {a: load(a) for a in ARMS}
keys = sorted(set(D["s2_01"]) & set(D["uni10"]))
res = {"scenes": len(keys)}
x = sum(D["uni10"][k]["ok"] and not D["s2_01"][k]["ok"] for k in keys)
y = sum(D["s2_01"][k]["ok"] and not D["uni10"][k]["ok"] for k in keys)
m = x + y
res["success"] = {a: sum(D[a][k]["ok"] for k in keys) for a in ARMS}
res["paired_success"] = {"only_10step": x, "only_2step": y,
                         "sign_test_p": round(min(1, 2 * sum(comb(m, i) for i in range(min(x, y) + 1)) / 2 ** m), 4)}
print(f"{len(keys)} scenes; success 2-step {res['success']['s2_01']} / 10-step {res['success']['uni10']}; "
      f"only 10 {x}, only 2 {y}, sign test p = {res['paired_success']['sign_test_p']}")
res["metrics"] = {}
print(f"{'metric':12s} {'2-step med':>10s} {'10-step med':>11s} {'ratio med':>9s} {'10 > 2':>7s}")
for met in ("speed", "accel", "jerk", "accel/speed", "boundary", "act_jit"):
    a2 = np.array([D["s2_01"][k][met] for k in keys]); a10 = np.array([D["uni10"][k][met] for k in keys])
    ok = ~np.isnan(a2) & ~np.isnan(a10)
    r = a10[ok] / a2[ok]
    res["metrics"][met] = {"2step_median": round(float(np.median(a2[ok])), 4), "10step_median": round(float(np.median(a10[ok])), 4),
                           "ratio_median": round(float(np.median(r)), 3), "share_10_larger": round(float(np.mean(r > 1)), 3)}
    s = res["metrics"][met]
    print(f"{met:12s} {s['2step_median']:10.3f} {s['10step_median']:11.3f} {s['ratio_median']:9.2f} {s['share_10_larger']:7.0%}")
json.dump(res, open(f"{E}/summary.json", "w"), indent=1)

# viewer data
import os
os.makedirs(VIEW, exist_ok=True)
scenes = []
for k in keys:
    sc = {"task": k[0], "ep": k[1]}
    for a in ARMS:
        r = D[a][k]
        sc[a] = {"ok": r["ok"], "p": np.round(r["p"], 2).tolist(), "nc": r["nc"].tolist(),
                 "grip": np.round(r["grip"], 4).tolist(),
                 **{m_: round(float(r[m_]), 4) for m_ in ("speed", "accel", "jerk", "accel/speed")}}
    scenes.append(sc)
json.dump({"arms": ARMS, "summary": res, "scenes": scenes}, open(f"{VIEW}/data.json", "w"))

# static figure: 3 scenes with the largest 10-step / 2-step accel/speed ratio among scenes where both moved
cand = sorted(keys, key=lambda k: -D["uni10"][k]["accel/speed"] / max(D["s2_01"][k]["accel/speed"], 1e-9))[:3]
fig, ax = plt.subplots(3, 3, figsize=(15, 9))
for r_, k in enumerate(cand):
    for c, lab in enumerate("xyz"):
        for a, col, ls in (("s2_01", "#2a78d6", "-"), ("uni10", "#eb6834", "-")):
            p = D[a][k]["p"][:, c]
            ax[r_, c].plot(np.arange(len(p)) / 20, p, ls, color=col, lw=1.4,
                           label=f"{ARMS[a]} ({'success' if D[a][k]['ok'] else 'fail'})")
        ax[r_, c].set_title(f"{k[0]} #{k[1]} - end-effector {lab}", fontsize=10)
        ax[r_, c].set_xlabel("time (s)"); ax[r_, c].set_ylabel(f"{lab} (mm, base frame)")
        ax[r_, c].grid(alpha=.3)
    ax[r_, 0].legend(fontsize=8)
plt.tight_layout()
plt.savefig(f"{E}/traj_examples.png", dpi=110)
print("figure", f"{E}/traj_examples.png", "scenes", cand)
