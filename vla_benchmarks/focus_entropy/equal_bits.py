"""Analysis #2: reconstruction error of the vision-layer inputs at EQUAL average delta bits, for
  uniform   : one width b for every token, per-channel pow2 step over all tokens (= d5p / v4p / v3p in closed loop)
  camera    : front b_f / wrist b_w, per-camera per-channel pow2 step (= cam4 / cam2)
  tok-step  : realizable token-level mixed precision: one fixed per-channel step s_ch = 2^round(log2(c_ch * delta))
              (static prescale c folded into W), each token uses the fewest bits that hold its largest |q|
              (b = 0 if every q = 0, else smallest b in {2,3,4,5,6,8} with 2^(b-1)-1 >= max|q|, clipped at 8);
              sweeping delta traces the curve.  = progressive bit-planes with a per-token plane count.
  tok-step blk32 : same, but the plane count is chosen per (token, 32-channel block)  (MX-style granularity)
  tok-oracle: per-token width AND per-token pow2 step chosen by a Lagrangian (min sum err^2 + lam * bits); NOT an upper bound: one step per whole token is hurt by outlier channels
Error = sqrt(sum ||X1 - Xhat||^2 / sum ||X1||^2) over all tokens of the layer (same definition as rel_err of the
closed-loop stats); keyframe = previous frame exact.  Average bits = mean over all delta elements (the 1-3 bit
per-token width tag is ignored: < 0.01 bit / element at C >= 1024; the blk32 3-bit tag IS counted: +0.09).
usage: python equal_bits.py <out_prefix> groot=<dump.pt> [pi05=<dump.pt>]
"""
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, __import__("os").path.dirname(__file__))
from required_bits import load  # noqa: E402

WID = [0, 2, 3, 4, 5, 6, 8]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COL = {"uniform": "#666666", "camera": "#f47230", "tok-step": "#257de0", "tok-step blk32": "#0b4fa0",
       "tok-oracle": "#00b894"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False})


def p2(s):
    return torch.exp2(torch.ceil(torch.log2(s.clamp_min(1e-30))))


def chan_quant(d, X1, X0, qmax):
    """d5p-style: per-channel pow2 step over the given tokens -> squared error sum"""
    s8 = torch.maximum(X1.abs().amax(0), X0.abs().amax(0)).clamp_min(1e-8) / 127
    s = p2(torch.maximum(s8, d.abs().amax(0) / qmax))
    return ((d - torch.round(d / s).clamp(-qmax, qmax) * s) ** 2).sum().item()


def width_of(m):
    """bits needed to hold integer magnitude m (tensor) in {0,2,3,4,5,6,8}; >8 -> 8 (clipped)"""
    b = torch.full_like(m, 8.0)
    for w in reversed(WID[1:]):
        b = torch.where(m <= 2 ** (w - 1) - 1, torch.tensor(float(w)), b)
    return torch.where(m == 0, torch.tensor(0.0), b)


def tok_step(d, c, delta, block):
    s = torch.exp2(torch.round(torch.log2(c * delta)))
    q = torch.round(d / s)
    T, C = q.shape
    g = q.abs() if block is None else q.abs().reshape(T, C // block, block)
    b = width_of(g.amax(-1, keepdim=True))
    qmax = 2 ** (b - 1) - 1
    gq = (q if block is None else q.reshape(T, C // block, block))
    qc = torch.where(b == 0, torch.zeros_like(gq), torch.maximum(torch.minimum(gq, qmax), -qmax))
    e = ((d - qc.reshape(T, C) * s) ** 2).sum().item()
    bits = (b.expand_as(g).sum() + 3 * b.numel() if block else (b * C).sum()).item()   # + 3-bit width tag / block
    return e, bits


def tok_err_table(d, c):
    """per token, per width: squared error (original space) with a per-token pow2 step on d / c -> (T, len(WID))"""
    out = []
    d, w2 = d / c, c ** 2
    for w in WID:
        if w == 0:
            out.append((d ** 2 * w2).sum(1))
            continue
        qmax = 2 ** (w - 1) - 1
        s = p2(d.abs().amax(1, keepdim=True) / qmax)
        out.append(((d - torch.round(d / s).clamp(-qmax, qmax) * s) ** 2 * w2).sum(1))
    return torch.stack(out, 1)


def main(prefix, specs):
    res = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0.0]))   # (model) -> (strategy, param) -> [e2, bits, n]
    x2tot = defaultdict(float)
    for spec in specs:
        model, path = spec.split("=", 1)
        recs = [r for r in load(path, model) if r[0].startswith("vis")]
        # pi0.5 vision records are per camera; pair front/wrist records of the same layer & frame for camera/uniform
        for L, d, X1, c, lab in recs:
            X0 = X1 - d
            c = c.clamp_min(0.1 * c.median())                # robust prescale: channels ~0 in the first frame
            T, C = d.shape
            x2 = (X1 ** 2).sum().item()
            x2tot[model] += x2
            n = d.numel()

            def add(key, e, bits):
                acc = res[model][key]
                acc[0] += e; acc[1] += bits; acc[2] += n
            for w in WID[1:]:
                add(("uniform", w), chan_quant(d, X1, X0, 2 ** (w - 1) - 1), w * n)
            fr, wr = lab == "front", lab == "wrist"
            if model == "groot":
                for wf in WID[1:]:
                    for ww in WID[1:]:
                        if wf <= ww:
                            q = lambda m, w: chan_quant(d[m], X1[m], X0[m], 2 ** (w - 1) - 1) if m.any() else 0.0
                            add(("camera", (wf, ww)), q(torch.tensor(fr), wf) + q(torch.tensor(wr), ww),
                                (wf * fr.sum() + ww * wr.sum()) * C)
            for delta in np.exp2(np.arange(-12, -1, 0.5)):
                add(("tok-step", delta), *tok_step(d, c, float(delta), None))
                if C % 32 == 0:
                    add(("tok-step blk32", delta), *tok_step(d, c, float(delta), 32))
            E = tok_err_table(d, c)
            Wt = torch.tensor(WID, dtype=torch.float32) * C
            for lam in np.exp2(np.arange(-30, 6, 1.0)):
                j = (E + lam * x2 / n * Wt).argmin(1)          # lam scaled by mean energy per element
                add(("tok-oracle", lam), E.gather(1, j[:, None]).sum().item(), Wt[j].sum().item())

    out = open(f"{prefix}.txt", "w")

    def curve(model, strat, src=None):
        src = src or res[model]
        x2 = x2tot[model] if src is res[model] else None
        pts = []
        for (s, p), (e, b, n) in src.items():
            if s == strat:
                pts.append((b / n, (e / x2) ** 0.5, p))
        pts.sort()
        front = []                                           # lower envelope (Pareto)
        for pt in pts:
            if not front or pt[1] < front[-1][1]:
                front.append(pt)
        return pts, front

    def err_at(front, bits):
        """lowest error reachable with <= bits average"""
        ok = [e for b, e, _ in front if b <= bits + 1e-9]
        return min(ok) if ok else float("nan")

    def bits_at(front, err):
        ok = [b for b, e, _ in front if e <= err]
        return min(ok) if ok else float("nan")

    models = sorted(res)
    strats = ["uniform", "camera", "tok-step", "tok-step blk32", "tok-oracle"]
    for m in models:
        print(f"\n[{m}] vision layers pooled: error (rel, %) reachable at an average delta-bit budget", file=out)
        print(f"  {'budget':>6s} " + " ".join(f"{s:>15s}" for s in strats), file=out)
        for B in (1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 8):
            print(f"  {B:6.1f} " + " ".join(f"{100 * err_at(curve(m, s)[1], B):15.1f}" for s in strats), file=out)
        print(f"  average bits needed for a target error", file=out)
        for E in (0.02, 0.05, 0.088, 0.10, 0.15, 0.20):
            print(f"  err{100 * E:5.1f}% " + " ".join(f"{bits_at(curve(m, s)[1], E):15.2f}" for s in strats), file=out)
        print("  points (strategy, param, bits, err%):", file=out)
        for s in ("uniform", "camera"):
            for b, e, p in curve(m, s)[0]:
                print(f"    {s:8s} {str(p):10s} {b:5.2f} {100 * e:6.2f}", file=out)
    out.close()
    print(open(f"{prefix}.txt").read())

    fig, axes = plt.subplots(1, len(models), figsize=(5.6 * len(models), 4), squeeze=False)
    for ax, m in zip(axes[0], models):
        for s in strats:
            pts, front = curve(m, s)
            if not pts:
                continue
            if s in ("uniform",):
                ax.plot([p[0] for p in pts], [100 * p[1] for p in pts], "o-", color=COL[s], lw=2, ms=5,
                        label="uniform (d5p-style)")
                for b, e, p in pts:
                    ax.annotate(f"{p}b", (b, 100 * e), textcoords="offset points", xytext=(4, 4), fontsize=7,
                                color=INK2)
            elif s == "camera":
                ax.plot([p[0] for p in front], [100 * p[1] for p in front], "s--", color=COL[s], lw=1.5, ms=4,
                        label="per camera (best front/wrist pair)")
                for b, e, p in pts:
                    if p in ((4, 8), (2, 8)):
                        ax.plot(b, 100 * e, "s", color=COL[s], ms=8, mfc="white", mew=2)
                        ax.annotate(f"cam{p[0]} ({p[0]}b/{p[1]}b)", (b, 100 * e), textcoords="offset points",
                                    xytext=(6, -2), fontsize=7, color=COL[s])
            else:
                ax.plot([p[0] for p in front], [100 * p[1] for p in front], "-", color=COL[s], lw=2,
                        label={"tok-step": "per token (fixed step, variable planes)",
                               "tok-step blk32": "per token x 32-ch block",
                               "tok-oracle": "per token, own step + width (Lagrangian)"}[s])
        ax.axhline(8.8, color=INK2, lw=0.8, ls=":")
        ax.annotate("d5p closed loop ~8.8% (lossless SR)", (0.2, 9.2), fontsize=7, color=INK2)
        ax.set_yscale("log"); ax.set_ylim(0.5, 100); ax.set_xlim(0, 8.5)
        ax.set_xlabel("average delta bits per element"); ax.set_ylabel("vision input rel. error (%)")
        ax.set_title(f"{'GR00T N1.7' if m == 'groot' else 'pi0.5'} vision: error at equal bit budget",
                     fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{prefix}.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
