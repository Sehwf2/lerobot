"""Per-step view of Picard iterates (from cache_warmstart.py --cw_kmax 10 shadow runs).
usage: vla_benchmarks/vlabench/.venv/bin/python vla_benchmarks/actioncache/picard_steps_report.py <steps_dir>
Prints, per init, the k x i table of mean rms(x_i^k - x_i^seq) over the 7 real action dims (normalized space),
i = 1..10 (x_10 = final chunk), k = 0 (guess) .. 10, and the same for the per-iteration update |x_i^k - x_i^{k-1}|.
Writes <steps_dir>/picard_steps.png (heatmaps, log color) and picard_steps_example.png (one inference, one action
dim: value of x_i after each iteration vs the sequential value).
"""

import glob
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

D_ = sys.argv[1]
dist, upd = [], []
for d in sorted(glob.glob(os.path.join(D_, "s[0-9]"))):
    z = np.load(os.path.join(d, "cw_shadow.npz"))
    dist.append(z["dist"]); upd.append(z["upd"]); inits = list(z["inits"])
dist, upd = np.concatenate(dist), np.concatenate(upd)          # (n, init, k, i)
n, _, K1, T1 = dist.shape
SHOW = ["zero", "onestep", "nn_mean"]
np.set_printoptions(linewidth=200)
print(f"{n} inferences; rows k = iteration (0 = initial guess), cols i = state x_i (x_10 = final action chunk)")
for name in SHOW:
    j = inits.index(name)
    for lab, A in (("distance to sequential x_i", dist), ("update |x_i^k - x_i^(k-1)|", upd)):
        M = np.nanmean(A[:, j], 0)
        print(f"\n== {name}: {lab}")
        print("  k \\ i " + "".join(f"{i:>8d}" for i in range(1, T1)))
        for k in range(K1):
            if np.all(np.isnan(M[k, 1:])):
                continue
            print(f"  {k:>5d} " + "".join(f"{v:8.4f}" if not np.isnan(v) else "       -" for v in M[k, 1:]))

fig, axes = plt.subplots(2, len(SHOW), figsize=(5 * len(SHOW), 8.5), constrained_layout=True)
for c, name in enumerate(SHOW):
    j = inits.index(name)
    for r, (lab, A) in enumerate((("distance to sequential", dist), ("update vs previous iteration", upd))):
        M = np.nanmean(A[:, j], 0)[:, 1:]
        ax = axes[r, c]
        im = ax.imshow(np.log10(np.clip(M, 1e-4, None)), cmap="viridis", vmin=-4, vmax=0.3, aspect="auto")
        for k in range(M.shape[0]):
            for i in range(M.shape[1]):
                if not np.isnan(M[k, i]):
                    ax.text(i, k, f"{M[k, i]:.3f}" if M[k, i] >= 0.001 else "<.001", ha="center", va="center",
                            fontsize=6.5, color="white" if np.log10(max(M[k, i], 1e-4)) < -1.5 else "black")
        ax.set_xticks(range(T1 - 1), [f"x{i}" for i in range(1, T1)])
        ax.set_yticks(range(K1), [str(k) for k in range(K1)])
        ax.set_xlabel("denoising state")
        ax.set_ylabel("Picard iteration k")
        ax.set_title(f"{name}: {lab}", fontsize=10)
fig.colorbar(im, ax=axes, label="log10 rms (7 action dims, normalized)", shrink=0.6)
fig.savefig(os.path.join(D_, "picard_steps.png"), dpi=130)

raw = torch.load(os.path.join(sorted(glob.glob(os.path.join(D_, "s[0-9]")))[0], "cw_raw.pt"), weights_only=False)
ex = raw[min(3, len(raw) - 1)]
fig, axes = plt.subplots(1, len(SHOW), figsize=(5 * len(SHOW), 4), constrained_layout=True, sharey=True)
dim, tok = 0, 0
for c, name in enumerate(SHOW):
    j = list(ex["inits"]).index(name)
    P, ref = ex["picard"][j], ex["ref"][name]                 # (K1, 11, H, 7), (11, H, 7)
    ax = axes[c]
    ax.plot(range(T1), ref[:, tok, dim].numpy(), "k-o", lw=2.5, label="sequential", zorder=5)
    cm = plt.cm.plasma(np.linspace(0, 0.9, K1))
    for k in range(K1):
        y = P[k, :, tok, dim].numpy()
        if not np.all(np.isnan(y)):
            ax.plot(range(T1), y, "-", color=cm[k], lw=1, alpha=0.9, label=f"k={k}" if k in (0, 1, 2, 3, 4, 5, 6, 10) else None)
    ax.set_xticks(range(T1), [f"x{i}" for i in range(T1)])
    ax.set_title(f"{name} (action token {tok}, dim {dim})", fontsize=10)
    ax.set_xlabel("denoising state")
axes[0].set_ylabel("value (normalized)")
axes[-1].legend(fontsize=7, loc="best")
fig.savefig(os.path.join(D_, "picard_steps_example.png"), dpi=130)
print(f"\nwrote {D_}/picard_steps.png, picard_steps_example.png")
