"""Delta range per benchmark, all on the same 8-bit grid (per-channel step s8 = max(amax X_t, amax X_t-1) / 127).
A) closed-loop d8 stats of pi0.5 (bench_dq/<bench>/d8/**/vlm_dq_stats.json, all inferences of the eval):
   share of elements with |q| = 0, <= 1, <= 7, <= 15, <= 127, > 127 and rel_delta = ||dX|| / ||X||, per group.
B) dump-based (one episode, 7 consecutive pairs), vision layers pooled, split PER CAMERA, for pi0.5 LIBERO / VLABench /
   RoboCasa and GR00T LIBERO: same buckets + |q| p50 / p90 / p99 and the token-level share of all-zero tokens.
usage: python delta_range.py  (run from the lerobot root) -> eval_logs/groot/plots/delta_range.txt
"""
import glob
import json
from collections import defaultdict

import numpy as np
import torch

OUT = "eval_logs/groot/plots/delta_range.txt"
B = "eval_logs/bench_dq"
CL = {"pi0.5 LIBERO-Spatial": f"{B}/libero_spatial/d8", "pi0.5 LIBERO-Object": f"{B}/libero_object/d8",
      "pi0.5 LIBERO-Goal": f"{B}/libero_goal/d8", "pi0.5 LIBERO-10": f"{B}/libero_10/d8",
      "pi0.5 VLABench": f"{B}/vlabench/d8", "pi0.5 RoboCasa": f"{B}/robocasa/d8"}
DUMPS = {"pi0.5 LIBERO-10": (f"{B}/dump/lib/dump.pt", ["front", "wrist", None]),
         "pi0.5 VLABench": (f"{B}/dump/vla/dump.pt", ["front", "second", "wrist"]),
         "pi0.5 RoboCasa": (f"{B}/dump/rc/dump.pt", ["left", "wrist", "right"]),
         "GR00T LIBERO-10": ("eval_logs/groot/dump/l10_t0.pt", "packed")}
lines = []


def P(s=""):
    print(s)
    lines.append(s)


P("A) closed loop, pi0.5, d8 (8-bit grid), all inferences.  % of delta elements with |q| in bucket")
P(f"  {'benchmark':22s} {'group':6s} {'infer':>6s}   {'=0':>5s} {'<=1':>5s} {'<=7':>5s} {'<=15':>5s} {'<=127':>6s} "
  f"{'>127':>5s}   rel_delta")
for bench, d in CL.items():
    fs = glob.glob(f"{d}/**/vlm_dq_stats.json", recursive=True) + glob.glob(f"{d}/vlm_dq_stats.json")
    zs = [json.load(open(f)) for f in sorted(set(fs))]
    w = np.array([z["inferences"] for z in zs], float)
    for g in ("vision", "proj", "vlm"):
        v = {k: np.average([z[g][k] for z in zs], weights=w) for k in ("z0", "z2", "z4", "z16", "z8")}
        rd = np.average([z[g + "_d"]["rel_delta"] for z in zs], weights=w)
        P(f"  {bench:22s} {g:6s} {int(w.sum()):6d}   {100 * v['z0']:5.1f} {100 * v['z2']:5.1f} {100 * v['z4']:5.1f} "
          f"{100 * v['z16']:5.1f} {100 * v['z8']:6.1f} {100 * (1 - v['z8']):5.1f}   {rd:.2f}")

P("\nB) one episode (7 consecutive pairs), vision encoder layers pooled, per camera, 8-bit grid")
P(f"  {'benchmark':18s} {'camera':7s}   {'=0':>5s} {'<=1':>5s} {'<=7':>5s} {'<=15':>5s} {'<=127':>6s} {'>127':>5s}   "
  f"|q| p50  p90  p99   zero-tok  rel_delta")
for bench, (path, cams) in DUMPS.items():
    D = torch.load(path)
    acc = defaultdict(lambda: {"q": [], "d2": 0.0, "x2": 0.0, "zt": 0, "nt": 0})
    if cams == "packed":                                   # GR00T: X of consecutive inferences, front | wrist halves
        by = defaultdict(dict)
        for r in D:
            if "X" in r and r["name"].startswith("vis"):
                by[r["name"]][r["infer"]] = r
        pairs = []
        for name, rr in by.items():
            for i in sorted(rr):
                if i + 1 in rr and rr[i]["episode"] == rr[i + 1]["episode"] and rr[i]["X"].shape == rr[i + 1]["X"].shape:
                    X0, X1 = rr[i]["X"].float(), rr[i + 1]["X"].float()
                    h = X1.shape[0] // 2
                    pairs += [("front", X0[:h], X1[:h]), ("wrist", X0[h:], X1[h:])]
    else:                                                  # pi0.5: records carry X and prev, name '<layer>#<camera>'
        pairs = []
        for r in D:
            if "X" not in r or not r["name"].startswith("vis") or r.get("prev") is None:
                continue
            cam = cams[int(r["name"].split("#")[1])]
            if cam is not None:
                pairs.append((cam, r["prev"].float(), r["X"].float()))
    for cam, X0, X1 in pairs:
        both = torch.cat([X0, X1])                          # s8 from the whole camera's tokens of the two frames
        s8 = torch.maximum(X1.abs().amax(0), X0.abs().amax(0)).clamp_min(1e-8) / 127
        d = X1 - X0
        q = torch.round(d / s8).abs()
        a = acc[cam]
        a["q"].append(q.flatten()[torch.randperm(q.numel())[:200000]])
        a["d2"] += (d ** 2).sum().item(); a["x2"] += (X1 ** 2).sum().item()
        a["zt"] += (q.amax(1) == 0).sum().item(); a["nt"] += q.shape[0]
        del both
    for cam, a in acc.items():
        q = torch.cat(a["q"]).numpy()
        b = [np.mean(q == 0), np.mean(q <= 1), np.mean(q <= 7), np.mean(q <= 15), np.mean(q <= 127)]
        P(f"  {bench:18s} {cam:7s}   " + " ".join(f"{100 * x:5.1f}" for x in b[:4]) + f" {100 * b[4]:6.1f} "
          f"{100 * (1 - b[4]):5.1f}   {np.percentile(q, 50):7.0f} {np.percentile(q, 90):4.0f} {np.percentile(q, 99):4.0f}"
          f"   {100 * a['zt'] / a['nt']:7.1f}%  {(a['d2'] / a['x2']) ** 0.5:8.2f}")
open(OUT, "w").write("\n".join(lines) + "\n")
