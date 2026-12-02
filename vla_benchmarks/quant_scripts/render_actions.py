"""Compose a rollout video (left) with its 7 executed action dims as small multiples (right).

usage: python render_actions.py <run.npz> <reference.npz|-> <out.mp4> <hex color> [<out_compare.png>]
The reference run (e.g. the successful bf16 episode) is drawn as a muted gray line for context.
"""

import sys

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

run_p, ref_p, out_mp4, color = sys.argv[1:5]
out_png = sys.argv[5] if len(sys.argv) > 5 else None

SURFACE, INK, INK2, MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#b9b8b2", "#e6e5e0"
NAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
FPS = 20  # LIBERO control rate
plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.facecolor": SURFACE, "figure.facecolor": SURFACE,
})

run = np.load(run_p)
ref = None if ref_p == "-" else np.load(ref_p)
A, frames = run["actions"], run["frames"]
label = {"bf16*10": "bf16 (no quantization)", "t2r*10": "2-bit expert weights (t2r)"}.get(str(run["sched"]), str(run["sched"]))
ref_label = None if ref is None else {"bf16*10": "bf16", "t2r*10": "2-bit"}.get(str(ref["sched"]), str(ref["sched"]))
T = max(len(A), 0 if ref is None else len(ref["actions"]))


def toggles(a):
    g = np.sign(a[:, 6])
    idx = np.where(np.diff(g) != 0)[0] + 1
    return [(i, "close" if g[i] > 0 else "open") for i in idx]


def ylim(d):
    vals = [A[:, d]] + ([] if ref is None else [ref["actions"][:, d]])
    lo, hi = min(v.min() for v in vals), max(v.max() for v in vals)
    lo, hi = min(lo, 0), max(hi, 0)
    pad = 0.08 * (hi - lo + 1e-6)
    return lo - pad, hi + pad


fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
gs = fig.add_gridspec(7, 2, width_ratios=[1.0, 1.25], left=0.02, right=0.98, top=0.88, bottom=0.07, wspace=0.22, hspace=0.25)
ax_img = fig.add_subplot(gs[:, 0])
ax_img.axis("off")
im = ax_img.imshow(frames[0])
fig.text(0.02, 0.955, f"{str(run['task'])}", color=INK, fontsize=13, weight="bold")
status = "SUCCESS" if bool(run["success"]) else "FAIL"
fig.text(0.02, 0.915, f"pi0.5 · libero_10 task {int(run['task_id'])} · seed {int(run['seed'])} · {label} · {status} in {len(A)} steps",
         color=INK2, fontsize=11)
step_txt = fig.text(0.02, 0.025, "", color=INK2, fontsize=11)

axes, cursors = [], []
for d in range(7):
    ax = fig.add_subplot(gs[d, 1], sharex=axes[0] if axes else None)
    ax.axhline(0, color=GRID, lw=1)
    if ref is not None:
        ax.plot(ref["actions"][:, d], color=MUTED, lw=1.5, solid_capstyle="round")
    ax.plot(A[:, d], color=color, lw=2, solid_joinstyle="round", solid_capstyle="round")
    for k, (i, kind) in enumerate(toggles(A)):
        ax.axvline(i, color=GRID, lw=1)
        if d == 6:
            ax.text(i, 1.12 if k % 2 == 0 else 0.62, kind, color=INK2, fontsize=8, va="center", ha="center",
                    transform=ax.get_xaxis_transform(), bbox=dict(fc=SURFACE, ec="none", pad=0.5))
    ax.set_xlim(0, T)
    ax.set_ylim(*ylim(d))
    ax.set_ylabel(NAMES[d], rotation=0, ha="right", va="center", fontsize=10, labelpad=14)
    ax.tick_params(length=0, labelsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if d < 6:
        ax.tick_params(labelbottom=False)
    cursors.append(ax.axvline(0, color=INK2, lw=1))
    axes.append(ax)
axes[-1].set_xlabel(f"env step ({FPS} Hz) · policy replans every 10 steps")

handles = [plt.Line2D([], [], color=color, lw=2, label=label)]
if ref is not None:
    handles.append(plt.Line2D([], [], color=MUTED, lw=1.5, label=f"{ref_label} reference ({'success' if bool(ref['success']) else 'fail'}, {len(ref['actions'])} steps)"))
fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.955), frameon=False, fontsize=10, labelcolor=INK)

with imageio.get_writer(out_mp4, fps=FPS, codec="libx264", quality=7, macro_block_size=1) as w:
    for t in range(len(frames)):
        im.set_data(frames[t])
        x = min(t, len(A))
        for c in cursors:
            c.set_xdata([x, x])
        g = "closed" if t < len(A) and A[t, 6] > 0 else "open"
        step_txt.set_text(f"step {x:3d} / {len(A)}   t = {x / FPS:5.1f} s   gripper cmd: {g}")
        fig.canvas.draw()
        w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
print(f"wrote {out_mp4} ({len(frames)} frames)")

if out_png and ref is not None:
    fig2, axs = plt.subplots(7, 1, figsize=(10, 9), dpi=120, sharex=True)
    rc = {"bf16*10": "#2a78d6", "t2r*10": "#eb6834"}
    for d, ax in enumerate(axs):
        ax.axhline(0, color=GRID, lw=1)
        for r in (ref, run):
            ax.plot(r["actions"][:, d], color=rc.get(str(r["sched"]), INK2), lw=2)
        ax.set_ylim(*ylim(d))
        ax.set_ylabel(NAMES[d], rotation=0, ha="right", va="center", labelpad=14)
        ax.tick_params(length=0, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axs[-1].set_xlabel(f"env step ({FPS} Hz)")
    fig2.text(0.02, 0.985, f"{str(run['task'])}  (task {int(run['task_id'])}, seed {int(run['seed'])})", color=INK, fontsize=12, ha="left", va="top")
    fig2.legend(handles=[plt.Line2D([], [], color=rc.get(str(r["sched"]), INK2), lw=2,
                                    label=f"{ {'bf16*10': 'bf16', 't2r*10': '2-bit (t2r)'}.get(str(r['sched']), str(r['sched'])) }: "
                                          f"{'success' if bool(r['success']) else 'fail'} in {len(r['actions'])} steps") for r in (ref, run)],
                loc="upper left", bbox_to_anchor=(0.02, 0.955), frameon=False, ncol=2, fontsize=9)
    fig2.tight_layout(rect=(0, 0, 1, 0.92))
    fig2.savefig(out_png)
    print(f"wrote {out_png}")
