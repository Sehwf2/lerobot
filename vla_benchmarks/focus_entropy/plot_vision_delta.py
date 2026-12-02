"""Vision-encoder frame-delta distributions (consecutive inferences of one episode), GR00T N1.7 vs pi0.5, from raw-X
dumps (closed_groot_dq.py GDQ_DUMP / closed_vlm_dq.py VDQ_DUMP).  Delta is measured on the 8-bit grid of both frames:
q = d / s8, s8 = per-channel max(amax_prev, amax_cur) / 127.
usage: python plot_vision_delta.py <groot_dump.pt> <pi05_dump.pt> <out_prefix>
Figures: <out>_ccdf.png  (P(|q| > x) per layer, front vs wrist camera, both models)
         <out>_token.png (per-token ||dx|| / ||x|| by depth, front vs wrist, both models)
         <out>_hist.png  (signed q histogram at first / middle / last layer, GR00T)
"""
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

C_FRONT, C_WRIST = "#257de0", "#f47230"          # categorical slots 1-2 (validated default palette)
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2})


def load(path, model):
    """-> {layer: [(q (tokens, C) float, X1, cam index per token)]} over consecutive same-episode pairs."""
    D = torch.load(path)
    rec = defaultdict(dict)
    for r in D:
        rec[r["name"]][r["infer"]] = r
    meta = rec.pop("_inputs", None) or rec.pop("_pixels", None)
    out = defaultdict(list)
    for name, by in rec.items():
        L = name.split("#")[0]
        if not L.startswith("vis"):
            continue
        if model == "pi05":                       # vision tower runs once per camera: call index = camera
            cam = int(name.split("#")[1])
            if cam > 1:                           # LIBERO 3rd camera slot is empty
                continue
        for i in sorted(by):
            if i + 1 not in by or by[i]["episode"] != by[i + 1]["episode"]:
                continue
            X0, X1 = by[i]["X"].float(), by[i + 1]["X"].float()
            if X0.shape != X1.shape:
                continue
            s8 = torch.maximum(X0.abs().amax(0), X1.abs().amax(0)).clamp_min(1e-8) / 127
            q = (X1 - X0) / s8
            if model == "pi05":
                cams = torch.full((q.shape[0],), cam)
            else:                                 # Qwen3-VL: both cameras packed in one sequence, equal halves
                n = q.shape[0]
                cams = torch.cat([torch.zeros(n // 2), torch.ones(n - n // 2)]).long()
            out[L].append((q, X1, X0, cams))
    return out


def depth(L):
    return int("".join(c for c in L.split(".")[0] if c.isdigit()))


def main(groot_path, pi_path, prefix):
    G = load(groot_path, "groot")
    P = load(pi_path, "pi05")
    # camera order: GR00T input features are (wrist_image, image) -> half 0 = wrist, half 1 = front;
    # pi0.5 LIBERO: camera 0 = image (front), 1 = image2 (wrist)
    # GR00T half order is not documented in the config: decide from data (fixed front camera has more unchanged
    # tokens at the patch-embedding output than the moving wrist camera)
    z = [float(torch.cat([(q[cams == c].abs() < .5).all(1).float() for q, _, _, cams in G["vis0.qkv"]]).mean())
         for c in (0, 1)]
    gcam = {0: "front", 1: "wrist"} if z[0] > z[1] else {0: "wrist", 1: "front"}
    print(f"GR00T vis0 all-zero token share per half {z} -> {gcam}")
    pcam = {0: "front", 1: "wrist"}
    col = {"front": C_FRONT, "wrist": C_WRIST}

    # ---- 1. CCDF of |q| at three depths, both models
    gl = [L for L in ("vis0.qkv", "vis12.fc1", "vis23.fc2", "vis12.fc2") if L in G]
    pl = [L for L in ("vis0.qkv", "vis13.fc1", "vis26.fc2", "vis13.fc2") if L in P]
    fig, axes = plt.subplots(2, len(gl), figsize=(3.1 * len(gl), 5.4), sharex=True, sharey=True)
    xs = np.logspace(-1, 3, 200)
    for row, (M, layers, cm, mname) in enumerate(((G, gl, gcam, "GR00T N1.7"), (P, pl, pcam, "pi0.5"))):
        for k, L in enumerate(layers):
            ax = axes[row, k]
            for c in (0, 1):
                a = torch.cat([q[cams == c].abs().flatten() for q, _, _, cams in M[L]]).numpy()
                a = np.sort(a)
                ccdf = 1 - np.searchsorted(a, xs, side="right") / len(a)
                ax.plot(xs, np.maximum(ccdf, 1e-6), color=col[cm[c]], label=cm[c])
            for b, lab in ((0.5, "0"), (7.5, "4b"), (15.5, "5b"), (127.5, "8b")):
                ax.axvline(b, color=INK2, lw=0.8, ls=":")
                if row == 0:
                    ax.text(b, 1.25, lab, ha="center", va="bottom", fontsize=7, color=INK2)
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(1e-5, 1.0)
            ax.set_title(f"{mname}  {L}", fontsize=9, color=INK, pad=14 if row == 0 else 4)
            if k == 0:
                ax.set_ylabel("P(|q| > x)")
            if row == 1:
                ax.set_xlabel("|delta| in 8-bit grid steps (x)")
    axes[0, 0].legend(frameon=False, loc="lower left")
    fig.suptitle("Vision-encoder input delta between consecutive inferences (fraction of elements above x)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(f"{prefix}_ccdf.png", dpi=150)

    # ---- 2. per-token relative delta by depth
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (M, cm, mname, part) in zip(axes, ((G, gcam, "GR00T N1.7 (24 blocks)", "fc1"),
                                               (P, pcam, "pi0.5 SigLIP (27 blocks)", "fc1"))):
        for c in (0, 1):
            Ls = sorted([L for L in M if L.endswith(part) or L.endswith("qkv")], key=lambda L: (depth(L), L))
            Ls = [L for L in Ls if not (L.endswith("qkv") and any(depth(L) == depth(x) and x.endswith(part)
                                                                   for x in Ls))]
            ds, p10, p50, p90 = [], [], [], []
            for L in Ls:
                r = torch.cat([((X1 - X0)[cams == c].norm(dim=1) / X1[cams == c].norm(dim=1).clamp_min(1e-6))
                               for _, X1, X0, cams in M[L]])
                ds.append(depth(L)); p10.append(float(r.quantile(.1))); p50.append(float(r.quantile(.5)))
                p90.append(float(r.quantile(.9)))
            ax.fill_between(ds, p10, p90, color=col[cm[c]], alpha=0.15, lw=0)
            ax.plot(ds, p50, color=col[cm[c]], marker="o", ms=4, label=f"{cm[c]} camera (median, p10-p90)")
        ax.set_title(mname, fontsize=9, color=INK)
        ax.set_xlabel("vision block (input of attn / MLP)")
        ax.set_yscale("log")
    axes[0].set_ylabel("per-token ||dx|| / ||x||")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("How much each vision token changes between consecutive inferences", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(f"{prefix}_token.png", dpi=150)

    # ---- 3. signed histogram (GR00T), first / middle / last
    fig, axes = plt.subplots(1, len(gl), figsize=(3.1 * len(gl), 3.0), sharey=True)
    bins = np.arange(-40.5, 41.5, 1)
    for ax, L in zip(axes, gl):
        for c in (1, 0):
            a = torch.cat([q[cams == c].flatten() for q, _, _, cams in G[L]]).clamp(-40, 40).round().numpy()
            h, _ = np.histogram(a, bins=bins)
            ax.step(bins[:-1] + 0.5, h / h.sum(), where="mid", color=col[gcam[c]], label=gcam[c])
        ax.axvspan(-15.5, 15.5, color=GRID, alpha=0.5, lw=0)
        ax.set_yscale("log"); ax.set_title(f"GR00T {L}", fontsize=9, color=INK)
        ax.set_xlabel("q = delta / 8-bit step (clipped to +-40)")
    axes[0].set_ylabel("fraction of elements")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Signed delta histogram (shaded = 5-bit range at the 8-bit step; d5p widens the step instead)",
                 fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(f"{prefix}_hist.png", dpi=150)

    # numbers
    for M, cm, mname in ((G, gcam, "groot"), (P, pcam, "pi05")):
        for L in sorted(M, key=lambda L: (depth(L), L)):
            for c in (0, 1):
                a = torch.cat([q[cams == c].abs().flatten() for q, _, _, cams in M[L]])
                print(f"{mname:6s} {L:11s} {cm[c]:5s} zero {float((a < .5).float().mean()):.3f}  <=7 "
                      f"{float((a < 7.5).float().mean()):.3f}  <=15 {float((a < 15.5).float().mean()):.3f}  "
                      f"p50 {float(a.median()):.1f}  p99 {float(a.quantile(.99)) if a.numel() < 16e6 else -1:.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:4])
