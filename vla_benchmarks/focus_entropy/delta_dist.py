"""Distribution of frame-to-frame deltas of the VLM prefix inputs, from closed_vlm_dq.py dumps (VDQ_DUMP, raw bf16 X of
consecutive inferences in one episode).  usage: python delta_dist.py <name>=<dump.pt>[,cam0,cam1,...] ...
Per pair of consecutive inferences (same episode):
  pixels   : |delta| in 8-bit pixel levels per camera; share of unchanged pixels and of fully unchanged 14x14 patches
  linears  : q = round(dX / s8), s8 = per-channel max(amax_cur, amax_prev) / 127 (the d8 grid);
             element histogram of |q|, token-level sparsity (tokens with all / >= 90 % of channels at q = 0),
             per-token relative delta ||dx_t|| / ||x_t|| (p10 / p50 / p90); vision split per camera, VLM per token group.
"""
import sys
from collections import defaultdict

import torch

BINS = [(0, 0), (1, 1), (2, 3), (4, 7), (8, 15), (16, 63), (64, 10**9)]
BIN_NAMES = ["0", "1", "2-3", "4-7", "8-15", "16-63", "64+"]


def pct(x):
    return f"{100 * x:5.1f}"


def qhist(aq):
    n = aq.numel()
    return [float(((aq >= lo) & (aq <= hi)).sum()) / n for lo, hi in BINS]


def token_stats(d, X, aq):
    z = (aq == 0).float().mean(1)                      # per-token share of zero channels
    r = d.norm(dim=1) / X.norm(dim=1).clamp_min(1e-6)
    qs = torch.quantile(r, torch.tensor([0.1, 0.5, 0.9]))
    return float((z == 1).float().mean()), float((z >= 0.9).float().mean()), float(z.mean()), [float(v) for v in qs]


def analyze(label, path, cams):
    D = torch.load(path)
    rec = defaultdict(dict)                            # name -> infer -> record
    for r in D:
        rec[r["name"]][r["infer"]] = r
    pix = rec.pop("_pixels")
    pairs = [(i, i + 1) for i in sorted(pix) if i + 1 in pix and pix[i]["episode"] == pix[i + 1]["episode"]]
    ncam = len(pix[pairs[0][0]]["images"])
    cams = (cams + [f"cam{k}" for k in range(ncam)])[:ncam]
    valid_cam = pix[pairs[0][0]]["img_valid"]
    print(f"\n=== {label}: {len(pairs)} consecutive-inference pairs, cameras {cams} (valid {valid_cam})")

    print("  pixels (8-bit levels)        unchanged(<=0.5)  <=2    <=8    >32   | fully-unchanged 14x14 patches  mean|d|")
    for k in range(ncam):
        if not valid_cam[k]:
            continue
        acc = defaultdict(float)
        for a, b in pairs:
            p0 = (pix[a]["images"][k].float() + 1) * 127.5
            p1 = (pix[b]["images"][k].float() + 1) * 127.5
            d = (p1 - p0).abs()                        # (3, 224, 224)
            acc["u"] += float((d <= 0.5).float().mean())
            acc["2"] += float((d <= 2).float().mean())
            acc["8"] += float((d <= 8).float().mean())
            acc["32"] += float((d > 32).float().mean())
            patch = d.reshape(3, 16, 14, 16, 14).amax(dim=(0, 2, 4))
            acc["pu"] += float((patch <= 0.5).float().mean())
            acc["p2"] += float((patch <= 2).float().mean())
            acc["m"] += float(d.mean())
        n = len(pairs)
        print(f"    {cams[k]:26s} {pct(acc['u'] / n)}%          {pct(acc['2'] / n)}  {pct(acc['8'] / n)}  "
              f"{pct(acc['32'] / n)}  | {pct(acc['pu'] / n)}% (<=0.5)  {pct(acc['p2'] / n)}% (<=2)     {acc['m'] / n:5.2f}")

    tv = pix[pairs[0][0]]["tok_valid"]
    ntok = tv.numel()
    groups = {f"img:{cams[k]}": torch.arange(256 * k, 256 * (k + 1)) for k in range(ncam) if valid_cam[k]}
    groups["text"] = torch.nonzero(tv[256 * ncam:]).flatten() + 256 * ncam
    print("  linear inputs: |q| histogram (% of elements) on the 8-bit grid  |  tokens all-zero / >=90% zero / mean zero"
          "  |  per-token ||dx||/||x|| p10 p50 p90")
    print(f"    {'layer':12s} {'part':22s} " + " ".join(f"{b:>5s}" for b in BIN_NAMES))
    layers = sorted({n.split('#')[0] for n in rec}, key=lambda s: (s[:2] != "vi", s != "proj",
                                                                   int(''.join(c for c in s.split('.')[0] if c.isdigit()) or 0), s))
    for L in layers:
        calls = sorted(n for n in rec if n.split("#")[0] == L)
        parts = []
        if L.startswith("vis") or L == "proj":
            parts = [(cams[int(c.split('#')[1])], c, None) for c in calls if valid_cam[int(c.split('#')[1])]]
        else:
            parts = [(g, calls[0], idx) for g, idx in groups.items()]
        for part, name, idx in parts:
            H, T = [0.0] * len(BINS), [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            n = 0
            for a, b in pairs:
                if a not in rec[name] or b not in rec[name]:
                    continue
                X0, X1 = rec[name][a]["X"].float(), rec[name][b]["X"].float()
                if X0.shape != X1.shape:
                    continue
                if idx is not None:
                    X0 = X0.reshape(-1, ntok, X0.shape[-1])[0, idx]
                    X1 = X1.reshape(-1, ntok, X1.shape[-1])[0, idx]
                s8 = torch.maximum(X0.abs().amax(0), X1.abs().amax(0)).clamp_min(1e-8) / 127
                d = X1 - X0
                aq = torch.round(d / s8).abs()
                H = [h + v for h, v in zip(H, qhist(aq))]
                a0, a9, zm, qs = token_stats(d, X1, aq)
                T = [t + v for t, v in zip(T, [a0, a9, zm] + qs)]
                n += 1
            if not n:
                continue
            print(f"    {L:12s} {part:22s} " + " ".join(f"{100 * h / n:5.1f}" for h in H) +
                  f"   | {pct(T[0] / n)} {pct(T[1] / n)} {pct(T[2] / n)}  | {T[3] / n:.2f} {T[4] / n:.2f} {T[5] / n:.2f}")


for arg in sys.argv[1:]:
    label, rest = arg.split("=", 1)
    path, *cams = rest.split(",")
    analyze(label, path, cams)
