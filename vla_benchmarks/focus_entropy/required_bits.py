"""How many delta bits does each TOKEN need?  (justification analysis for token-level mixed precision)
For every dumped linear input, every pair of consecutive inferences (same episode), every token t:
  d_t = X1_t - X0_t;  b-bit symmetric quant with a per-token (or per-token 32-channel block, MX-style) pow2 step
  s = 2^ceil(log2(amax|d| / qmax_b)), qmax_b = 2^(b-1) - 1  (b = 2 -> {-1, 0, +1})
  err_t(b) = ||d_t - Q_b(d_t)|| / ||X1_t||  (error of the reconstructed layer input, relative to the token)
  required bits = smallest b in {0, 2, 3, 4, 5, 6, 8, 10, 12} with err_t(b) <= eps   (b = 0: skip, ||d_t|| <= eps ||X1_t||)
Optional static per-channel pre-scale c (folded into W): c = per-channel amax of the episode's first dumped frame;
the delta is quantized as d / c (removes channel outliers / massive activations from the per-token step).
Strategies compared at the same accuracy target (every token err <= eps) -> average bits:
  token     : per-token required bits (mixed precision, the proposal)
  camera    : one width per camera = p99 of its tokens' required bits (cam4-like)
  uniform   : one width for all tokens = p99 over all tokens (d5p-like)
usage: python required_bits.py <out_prefix> groot=<dump.pt> [pi05=<dump.pt>]
"""
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

BITS = [0, 2, 3, 4, 5, 6, 8, 10, 12]
EPS = [0.02, 0.05, 0.10]
C_FRONT, C_WRIST, C_TEXT = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


def qerr(d, b, block):
    """per-token error norm ||d - Q_b(d)|| for d (T, C); block = None (per token) or 32 (MX-style blocks)."""
    if b == 0:
        return d.norm(dim=1)
    qmax = 2 ** (b - 1) - 1
    T, C = d.shape
    g = d if block is None else d.reshape(T, C // block, block)
    amax = g.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    s = torch.exp2(torch.ceil(torch.log2(amax / qmax)))
    e = g - torch.round(g / s).clamp(-qmax, qmax) * s
    return e.reshape(T, C).norm(dim=1)


def required(d, x1n, eps, block):
    req = torch.full((d.shape[0],), 99.0)
    for b in reversed(BITS):                          # smallest b that meets eps
        ok = qerr(d, b, block) <= eps * x1n
        req = torch.where(ok, torch.tensor(float(b)), req)
    return req


def load(path, model):
    """-> list of (layer, group, d (T,C), X1 norm (T,), group label per token)"""
    D = torch.load(path)
    rec = defaultdict(dict)
    for r in D:
        rec[r["name"]][r["infer"]] = r
    meta = rec.pop("_pixels", None)
    rec.pop("_inputs", None)
    first = {}
    out = []
    for name, by in rec.items():
        L = name.split("#")[0]
        if model == "pi05" and (L.startswith("vis") or L == "proj") and int(name.split("#")[1]) > 1:
            continue                                  # empty 3rd camera slot
        ks = sorted(by)
        c = by[ks[0]]["X"].float().abs().amax(0).clamp_min(1e-6)   # static per-channel scale from the first frame
        for i in ks:
            if i + 1 not in by or by[i]["episode"] != by[i + 1]["episode"]:
                continue
            X0, X1 = by[i]["X"].float(), by[i + 1]["X"].float()
            if X0.shape != X1.shape:
                continue
            T = X1.shape[0]
            if model == "groot":
                lab = np.array(["front"] * (T // 2) + ["wrist"] * (T - T // 2))
            elif L.startswith("vis") or L == "proj":
                lab = np.array([["front", "wrist"][int(name.split("#")[1])]] * T)
            else:                                     # pi0.5 VLM: 3 image slots of 256 tokens, then text
                tv = meta[i + 1]["tok_valid"]
                lab = np.array(["front"] * 256 + ["wrist"] * 256 + ["pad"] * 256 + ["text"] * (tv.numel() - 768))
                keep = tv.numpy() & (lab != "pad")
                X0, X1, lab = X0[keep], X1[keep], lab[keep]
            out.append((L, X1 - X0, X1, c, lab))
    return out


def main(prefix, specs):
    rows = []                                         # (model, layer, label, eps, variant, req array)
    for spec in specs:
        model, path = spec.split("=", 1)
        for L, d, X1, c, lab in load(path, model):
            for variant, block, pre in (("token", None, False), ("token+c", None, True), ("blk32+c", 32, True)):
                dd, xx = (d / c, X1 / c) if pre else (d, X1)
                if block and dd.shape[1] % block:
                    continue
                xn = xx.norm(dim=1).clamp_min(1e-12)
                for eps in EPS:
                    r = required(dd, xn, eps, block).numpy()
                    for g in np.unique(lab):
                        rows.append((model, L, g, eps, variant, r[lab == g]))
    agg = defaultdict(list)
    for m, L, g, eps, v, r in rows:
        agg[(m, L, g, eps, v)].append(r)
    agg = {k: np.concatenate(v) for k, v in agg.items()}

    def layers_of(m):
        ls = sorted({k[1] for k in agg if k[0] == m},
                    key=lambda s: (not s.startswith("vis"), s.startswith("lm"),
                                   int("".join(ch for ch in s.split(".")[0] if ch.isdigit()) or 0), s))
        return ls

    # ---- table
    print("required delta bits per token (share of tokens per width), variant token+c (static channel prescale)")
    for m in sorted({k[0] for k in agg}):
        for eps in EPS:
            print(f"\n[{m}] eps = {eps:.2f}   widths: " + " ".join(f"{b:>4d}" for b in BITS) + "   >12 | mean | "
                  "avg bits: token / camera(p99) / uniform(p99)")
            for L in layers_of(m):
                gs = [g for g in ("front", "wrist", "text") if (m, L, g, eps, "token+c") in agg]
                allr = np.concatenate([agg[(m, L, g, eps, "token+c")] for g in gs])
                uni = np.percentile(allr, 99)
                for g in gs:
                    r = agg[(m, L, g, eps, "token+c")]
                    h = [np.mean(r == b) for b in BITS]
                    cam = np.percentile(r, 99)
                    print(f"  {L:11s} {g:5s} " + " ".join(f"{100 * x:4.0f}" for x in h) +
                          f"  {100 * np.mean(r > 12):4.0f} | {np.mean(np.minimum(r, 16)):4.1f} | "
                          f"{np.mean(np.minimum(r, 16)):4.1f} / {cam:4.1f} / {uni:4.1f}")
    print("\nvariant comparison (mean required bits over all tokens, eps 0.05): token / token+c / blk32+c")
    for m in sorted({k[0] for k in agg}):
        for L in layers_of(m):
            vals = []
            for v in ("token", "token+c", "blk32+c"):
                rs = [agg[k] for k in agg if k[0] == m and k[1] == L and k[3] == 0.05 and k[4] == v]
                vals.append(np.mean(np.minimum(np.concatenate(rs), 16)) if rs else float("nan"))
            print(f"  {m:6s} {L:11s} " + " / ".join(f"{x:4.1f}" for x in vals))

    # ---- figure 1: stacked share of required widths, per layer, front vs wrist (GR00T + pi0.5), eps 0.05
    models = sorted({k[0] for k in agg})
    eps = 0.05
    cols = plt.get_cmap("Blues")(np.linspace(0.15, 0.95, len(BITS) + 1))
    fig, axes = plt.subplots(len(models), 1, figsize=(12, 3.6 * len(models)), squeeze=False)
    for ax, m in zip(axes[:, 0], models):
        labels, stacks = [], []
        keepL = {"vis0.qkv", "vis4.qkv", "vis8.fc1", "vis12.qkv", "vis12.fc1", "vis12.fc2", "vis16.fc1", "vis23.qkv",
                 "vis23.fc2", "vis6.fc1", "vis13.qkv", "vis13.fc1", "vis13.fc2", "vis26.qkv", "vis26.fc2", "proj",
                 "lm0.qkv", "lm9.qkv", "lm9.down", "lm16.down"}
        for L in [L for L in layers_of(m) if L in keepL]:
            for g in ("front", "wrist", "text"):
                if (m, L, g, eps, "token+c") in agg:
                    r = agg[(m, L, g, eps, "token+c")]
                    stacks.append([np.mean(r == b) for b in BITS] + [np.mean(r > 12)])
                    labels.append(f"{L}\n{g}")
        stacks = np.array(stacks).T
        x = np.arange(len(labels))
        bottom = np.zeros(len(labels))
        for j, (row, b) in enumerate(zip(stacks, BITS + [">12"])):
            ax.bar(x, row, 0.8, bottom=bottom, color=cols[j], edgecolor="white", linewidth=1,
                   label=f"{b} bit" if b != 0 else "0 (skip)")
            bottom += row
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=6.5, rotation=90)
        ax.set_ylim(0, 1); ax.set_ylabel("share of tokens")
        ax.set_title(f"{'GR00T N1.7' if m == 'groot' else 'pi0.5'}: delta bits each token needs for "
                     f"<= {int(eps * 100)}% error (per-token pow2 step, static channel prescale)", fontsize=9, color=INK)
    axes[0, 0].legend(ncol=10, fontsize=7, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.28))
    fig.tight_layout()
    fig.savefig(f"{prefix}_share.png", dpi=150)

    # ---- figure 2: CDF of required bits, front vs wrist, pooled over vision layers, three eps
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 3.4), squeeze=False, sharey=True)
    for ax, m in zip(axes[0], models):
        for g, colr in (("front", C_FRONT), ("wrist", C_WRIST)):
            for eps_, ls in zip(EPS, (":", "-", "--")):
                rs = [agg[k] for k in agg if k[0] == m and k[1].startswith("vis") and k[2] == g and k[3] == eps_
                      and k[4] == "token+c"]
                r = np.minimum(np.concatenate(rs), 14)
                xs = BITS + [14]
                ax.plot(range(len(xs)), [np.mean(r <= b) for b in xs], ls, color=colr, lw=2, marker="o", ms=3,
                        label=f"{g}, eps {int(eps_ * 100)}%")
        ax.set_xticks(range(len(BITS) + 1)); ax.set_xticklabels([str(b) for b in BITS] + [">12"])
        ax.set_xlabel("delta bits"); ax.set_title(f"{'GR00T N1.7' if m == 'groot' else 'pi0.5'} vision tokens",
                                                  fontsize=9, color=INK)
    axes[0, 0].set_ylabel("share of tokens satisfied")
    axes[0, 0].legend(fontsize=7, frameon=False)
    fig.suptitle("Cumulative share of tokens whose delta fits in b bits", fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(f"{prefix}_cdf.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
