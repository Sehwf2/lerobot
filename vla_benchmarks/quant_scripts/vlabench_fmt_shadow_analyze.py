"""Summary of vlabench_fmt_shadow.py outputs (eval_logs/vlabench/fmt_shadow/*/fmt_shadow.npz).
 1. per format: mean action error vs bf16 chunk (95% CI by bootstrap over episodes), median, pos / rot / grip parts,
    gripper flip rate, error / noise yardstick
 2. paired comparisons on the same inferences: share of inferences where A beats B, and an exact sign test over
    EPISODES (per-episode mean error), so correlated inferences of one episode count once
 3. per task mean error of the main formats
usage: python vlabench_fmt_shadow_analyze.py [root]
"""

import glob
import sys
from math import comb

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/vlabench/fmt_shadow"
E, EP, T, V = [], [], [], None
for j, f in enumerate(sorted(glob.glob(f"{root}/*/fmt_shadow.npz"))):
    d = np.load(f)
    V = list(d["variants"])
    E.append(d["err"])
    EP += [f"{j}:{e}" for e in d["episode"]]
    T += list(d["task"])
err, EP, T = np.concatenate(E), np.array(EP), np.array(T)          # err (N, variants, 5)
eps = sorted(set(EP))
epi = np.array([eps.index(e) for e in EP])
print(f"{len(err)} inferences, {len(eps)} episodes, {len(set(T))} tasks")
rng = np.random.default_rng(0)
ep_mean = np.stack([err[epi == i].mean(0) for i in range(len(eps))])  # (episodes, variants, 5)
ep_n = np.bincount(epi)
noise = err[:, V.index("noiseB"), 0].mean()


def ci(v):
    """bootstrap over episodes of the inference-weighted mean of variant v's total error."""
    x, w = ep_mean[:, v, 0], ep_n
    bs = [np.average(x[s], weights=w[s]) for s in (rng.integers(0, len(x), len(x)) for _ in range(2000))]
    return np.percentile(bs, [2.5, 97.5])


print("\n1) error vs bf16 chunk (normalized action space, mean over H=10 actions x 7 dims)")
print(f"{'format':18s} {'mean':>7s} {'95% CI':>17s} {'median':>7s} {'pos':>7s} {'rot':>7s} {'grip':>7s} "
      f"{'flip':>6s} {'/noise':>7s}")
order = sorted(range(len(V)), key=lambda v: err[:, v, 0].mean())
for v in order:
    m = err[:, v].mean(0)
    lo, hi = ci(v)
    print(f"{V[v]:18s} {m[0]:7.4f} [{lo:.4f},{hi:.4f}] {np.median(err[:, v, 0]):7.4f} {m[1]:7.4f} {m[2]:7.4f} "
          f"{m[3]:7.4f} {m[4]:6.3f} {m[0] / noise:7.3f}")


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


PAIRS = [("fp4_c", "int4_c"), ("fp4_c", "rbcq1.75_c"), ("nf4_c", "int4_c"), ("nf4_c", "rbcq1.75_c"),
         ("rbcq1.75_c+keep1", "rbcq1.75_c"), ("fp4_c+keep1", "fp4_c"), ("int4_c", "rbcq1.75_c"),
         ("fp4_g32", "int4_g32"), ("mxfp4", "int4_g32"), ("mxfp4", "fp4_g32"), ("nvfp4", "int4_g16"),
         ("nf4_g64", "int4_g64"), ("int4_g16", "int4_c"), ("nvfp4", "rbcq1.75_c")]
print("\n2) paired: A better on % of inferences; episodes where A / B has lower mean error; sign-test p")
for a, b in PAIRS:
    ia, ib = V.index(a), V.index(b)
    inf = (err[:, ia, 0] < err[:, ib, 0]).mean()
    xa = int((ep_mean[:, ia, 0] < ep_mean[:, ib, 0]).sum())
    xb = int((ep_mean[:, ib, 0] < ep_mean[:, ia, 0]).sum())
    r = err[:, ia, 0].mean() / err[:, ib, 0].mean()
    print(f"   {a:17s} vs {b:12s}  err ratio {r:5.2f}  A better {100 * inf:5.1f}% of inferences  "
          f"episodes {xa:2d} / {xb:2d}  p={sign_p(xa, xb):.4f}")
MAIN = ["int4_c", "rbcq1.75_c", "fp4_c", "nf4_c", "rbcq1.75_c+keep1", "int4_g32", "mxfp4", "nvfp4", "noiseB"]
print("\n3) per task mean error\n" + f"{'task':12s} {'n':>4s} " + " ".join(f"{m[:11]:>11s}" for m in MAIN))
for t in sorted(set(T)):
    k = T == t
    print(f"{t.replace('select_', '')[:12]:12s} {k.sum():4d} "
          + " ".join(f"{err[k, V.index(m), 0].mean():11.4f}" for m in MAIN))
