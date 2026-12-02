"""Summarize 2-bit vs bf16 paired episodes and per-phase 2-bit sensitivity.

usage: python analyze_failures.py <analysis_dir>
"""

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

A = sys.argv[1]
SURFACE, INK, INK2, GRID, C = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e0", "#eb6834"
plt.rcParams.update({"axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.facecolor": SURFACE, "figure.facecolor": SURFACE, "font.size": 10})


def toggles(a):
    g = np.sign(a[:, 6])
    i = np.where(np.diff(g) != 0)[0] + 1
    return [(int(k), "C" if g[k] > 0 else "O") for k in i]


# ---------- 1. paired episodes ----------
print("== paired episodes (same task, same init state, same seed) ==")
print(f"{'task':>4} {'ep':>2} | {'bf16':>12} | {'2-bit':>12} | {'diverge@':>8} | {'bf16 1st close':>14} | 2-bit gripper events")
pairs = []
for qf in sorted(glob.glob(f"{A}/multi_t2r_task*_ep*.npz")):
    bf = qf.replace("multi_t2r", "multi_bf16")
    if not os.path.exists(bf):
        continue
    q, b = np.load(qf), np.load(bf)
    qa, ba = q["actions"], b["actions"]
    m = min(len(qa), len(ba))
    d = np.abs(qa[:m, :3] - ba[:m, :3]).mean(1)
    roll = np.convolve(d, np.ones(10) / 10, mode="valid")
    div = int(np.argmax(roll > 0.2)) if (roll > 0.2).any() else -1
    bt = toggles(ba)
    first_close = next((k for k, t in bt if t == "C"), -1)
    qt = toggles(qa)
    pairs.append((int(q["task_id"]), qf, bf, bool(q["success"]), div, first_close))
    print(f"{int(q['task_id']):4d} {qf[-5]:>2} | {('ok ' if b['success'] else 'FAIL ') + str(len(ba)):>12} | "
          f"{('ok ' if q['success'] else 'FAIL ') + str(len(qa)):>12} | {div:8d} | {first_close:14d} | "
          f"{' '.join(f'{t}{k}' for k, t in qt[:8])}{' ...' if len(qt) > 8 else ''}  (|grip| {np.abs(qa[:, 6]).mean():.2f} vs {np.abs(ba[:, 6]).mean():.2f})")

# ---------- 2. per-phase sensitivity ----------
p = f"{A}/phase_sensitivity.npz"
if os.path.exists(p):
    z = np.load(p)
    D, cols = z["data"], list(z["cols"])
    col = {c: D[:, i] for i, c in enumerate(cols)}
    err = col["err"]
    print(f"\n== per-inference 2-bit error along bf16 rollouts: {len(err)} inferences, "
          f"{int(len(np.unique(col['task'] * 10 + col['ep'])))} episodes ==")

    def ci(x):
        if len(x) < 2:
            return np.nan, np.nan
        rng = np.random.default_rng(0)
        bs = [rng.choice(x, len(x)).mean() for _ in range(2000)]
        return np.percentile(bs, 2.5), np.percentile(bs, 97.5)

    groups = []
    t = col["to_next_toggle"]
    for lo, hi, name in [(0, 10, "toggle in next 10 steps"), (10, 20, "toggle in 10-20"), (20, 40, "toggle in 20-40"),
                         (40, 998, "toggle 40+ away"), (998, 1e9, "no toggle ahead")]:
        groups.append((name, err[(t >= lo) & (t < hi)]))
    sp = col["speed"]
    q1, q2 = np.quantile(sp, [1 / 3, 2 / 3])
    groups += [("slow (bottom 1/3 speed)", err[sp <= q1]), ("medium speed", err[(sp > q1) & (sp <= q2)]),
               ("fast (top 1/3 speed)", err[sp > q2])]
    groups += [("gripper open", err[col["gripper_closed"] == 0]), ("gripper closed", err[col["gripper_closed"] == 1])]
    print(f"{'phase':28s} {'n':>4s} {'mean err':>9s} {'95% CI':>17s}")
    rows = []
    for name, x in groups:
        lo, hi = ci(x)
        rows.append((name, len(x), x.mean() if len(x) else np.nan, lo, hi))
        print(f"{name:28s} {len(x):4d} {x.mean() if len(x) else np.nan:9.3f}   [{lo:.3f}, {hi:.3f}]")
    print(f"{'ALL':28s} {len(err):4d} {err.mean():9.3f}")
    dims = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
    near = t < 10
    print("per-dim error, toggle in next 10 steps vs 40+ away/no toggle:")
    for i, nm in enumerate(dims):
        e = col["e_" + ("grip" if nm == "gripper" else nm)]
        print(f"  {nm:8s} {e[near].mean():.3f} vs {e[t >= 40].mean():.3f}")

    fig, ax = plt.subplots(figsize=(8, 4.6), dpi=130)
    y = np.arange(len(rows))[::-1]
    for yi, (name, n, m, lo, hi) in zip(y, rows):
        ax.plot([lo, hi], [yi, yi], color=C, lw=2, solid_capstyle="round")
        ax.plot([m], [yi], "o", color=C, ms=8, mec=SURFACE, mew=2)
        ax.text(hi + 0.004, yi, f"{m:.3f}  (n={n})", va="center", color=INK2, fontsize=9)
    ax.axvline(err.mean(), color=GRID, lw=1)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.tick_params(length=0)
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("2-bit vs bf16 action error per inference (normalized units, mean ± 95% CI)")
    ax.set_title("2-bit expert error by task phase (same observation & noise)", loc="left", color=INK, fontsize=11)
    ax.set_xlim(left=0)
    fig.tight_layout()
    fig.savefig(f"{A}/phase_sensitivity.png")
    print(f"wrote {A}/phase_sensitivity.png")
