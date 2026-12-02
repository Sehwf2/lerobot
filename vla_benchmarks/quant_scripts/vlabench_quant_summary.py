"""Summary of eval_logs/vlabench/quant/<name>/noise<seed>_<shard>/*.jsonl: SR per schedule, per task, and paired
comparisons on identical (task, scene seed, noise seed) episodes (exact two-sided sign test on discordant pairs).
Episodes that crashed (PhysicsError etc.) in either run are excluded from that pair, as in the official evaluator.
usage: python vlabench_quant_summary.py [root]
"""

import glob
import json
import os
import sys
from math import comb

root = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/vlabench/quant"
runs = {}
for name in sorted(os.listdir(root)):
    eps = {}
    for f in glob.glob(f"{root}/{name}/noise*_*/*.jsonl"):
        ns = os.path.basename(os.path.dirname(f)).split("_")[0]
        for line in open(f):
            r = json.loads(line)
            if "error" not in r:
                eps[(ns, r["task"], r["episode"])] = r
    if eps:
        runs[name] = eps


def sign_p(a, b):
    n, k = a + b, min(a, b)
    return 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n)


tasks = sorted({k[1] for e in runs.values() for k in e})
print(f"{'schedule':8s} {'SR':>16s}  " + " ".join(t.replace('select_', '')[:9].rjust(9) for t in tasks))
for name, e in runs.items():
    s, n = sum(r["success"] for r in e.values()), len(e)
    per = [f"{sum(r['success'] for k, r in e.items() if k[1] == t)}/{sum(1 for k in e if k[1] == t)}" for t in tasks]
    print(f"{name:8s} {s:4d}/{n:<4d} {100 * s / max(n, 1):5.1f}%  " + " ".join(p.rjust(9) for p in per))
print("\npaired (same task, scene, noise seed): only-first / only-second succeeded, sign-test p")
pairs = [(a, "bf16") for a in runs if a != "bf16"] + [("late", "early")]
for a, b in pairs:
    if a in runs and b in runs:
        common = runs[a].keys() & runs[b].keys()
        x = sum(runs[a][k]["success"] and not runs[b][k]["success"] for k in common)
        y = sum(runs[b][k]["success"] and not runs[a][k]["success"] for k in common)
        sa, sb = (sum(runs[m][k]["success"] for k in common) for m in (a, b))
        print(f"{a:6s} vs {b:6s} n={len(common):4d}  SR {100 * sa / max(len(common), 1):5.1f}% vs "
              f"{100 * sb / max(len(common), 1):5.1f}%  discordant {x:3d} / {y:3d}  p={sign_p(x, y):.3f}")
