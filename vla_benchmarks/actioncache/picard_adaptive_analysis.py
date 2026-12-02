"""Compare adaptive-K stopping rules for Picard iteration from picard_shadow2.py logs (no GPU needed).

Rule: run K = 2 iterations; if the difficulty score after iteration 2 is above a threshold, run 2 more (K = 4).
Scores (all available after iteration 2 without extra forwards; dstep / dfin as defined in picard_shadow2.py):
  A_max      max_i dstep_i                                (rule used so far)
  B_late     mean dstep_i over the late steps i = 7..9 (t = 0.3..0.1)
  C_final    dfin: change of the final action between iterations 1 and 2
  D_paper    max_i dstep_i / t_i   (ParaDiGMS per-step tolerance tau * sigma_i with sigma_i = t_i; tau cancels)
  step_i     dstep_i of a single step i (to see which step carries the signal)
For every score: Spearman with err@K2, and the adaptive 2/4 result when the hardest q % of inferences get K = 4
(mean / p90 / max error, mean K). "oracle" ranks by the true err@K2 (upper bound for any score).
usage: python picard_adaptive_analysis.py <dir with shard*/picard_shadow2.npz> [init=onestep]
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
init = sys.argv[2] if len(sys.argv) > 2 else "onestep"
E, D, F = [], [], []
for f in sorted(glob.glob(str(root / "shard*" / "picard_shadow2.npz"))):
    d = np.load(f)
    j = list(d["inits"]).index(init)
    E.append(d["err"][:, j]), D.append(d["dstep"][:, j]), F.append(d["dfin"][:, j])
E, D, F = np.concatenate(E), np.concatenate(D), np.concatenate(F)   # (n, k), (n, k, step), (n, k)
n = len(E)
t = 1.0 - np.arange(10) / 10.0
d2 = D[:, 1]                                                         # per-step changes after iteration 2
scores = {"A_max": d2.max(1), "B_late": d2[:, 7:10].mean(1), "C_final": F[:, 1], "D_paper": (d2 / t).max(1),
          **{f"step_{i}": d2[:, i] for i in range(10)}, "oracle": E[:, 1]}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


res = {"n": n, "init": init, "fixed": {f"K{k}": {"mean": round(float(E[:, k - 1].mean()), 4),
                                                 "p90": round(float(np.percentile(E[:, k - 1], 90)), 4)}
                                       for k in (2, 3, 4)}, "rules": {}}
print(f"n={n} init={init} fixed: " + "  ".join(f"K{k} {E[:, k - 1].mean():.4f}" for k in (2, 3, 4)))
for name, s in scores.items():
    r = {"spearman_err_K2": round(spearman(s, E[:, 1]), 3)}
    for q in (30, 50):                                               # q % hardest -> K = 4
        hard = s >= np.percentile(s, 100 - q)
        e = np.where(hard, E[:, 3], E[:, 1])
        r[f"hard{q}"] = {"mean_K": round(2 + 2 * hard.mean(), 2), "mean": round(float(e.mean()), 4),
                         "p90": round(float(np.percentile(e, 90)), 4), "max": round(float(e.max()), 4)}
    res["rules"][name] = r
    print(f"{name:9s} rho {r['spearman_err_K2']:+.2f} | hard30 K {r['hard30']['mean_K']} err {r['hard30']['mean']:.4f} "
          f"p90 {r['hard30']['p90']:.4f} max {r['hard30']['max']:.3f} | hard50 K {r['hard50']['mean_K']} "
          f"err {r['hard50']['mean']:.4f} p90 {r['hard50']['p90']:.4f} max {r['hard50']['max']:.3f}")
json.dump(res, open(root / f"adaptive_rules_{init}.json", "w"), indent=1)
