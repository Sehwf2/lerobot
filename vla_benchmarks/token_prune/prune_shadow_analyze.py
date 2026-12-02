"""Analysis of prune_shadow.py outputs (eval_logs/vlabench/prune_shadow/*/prune_shadow.npz).
 1. action error of each pruning variant vs the full chunk, next to the noise yardstick (full chunk, other noise)
 2. does the gate signal predict pruning harm? Spearman rho between signal and top-k error, pooled and within task
    (within task = ranks taken inside each task, so task identity cannot create the correlation)
 3. gating: prune only the X% of inferences with the lowest signal -> mean error of the pruned ones,
    vs random gate (= mean over all) and oracle gate (the X% with the truly smallest error)
usage: python prune_shadow_analyze.py [root]
"""

import glob
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/vlabench/prune_shadow"
D = [np.load(f) for f in sorted(glob.glob(f"{root}/*/prune_shadow.npz"))]
V = [str(v) for v in D[0]["variants"]]
DL = int(D[0]["decide_layer"])
cat = lambda k: np.concatenate([d[k] for d in D])
err, task, ent_head, ent_score, cover, mass = (cat(k) for k in ("err", "task", "ent_head", "ent_score", "cover", "mass"))
n = len(err)
print(f"{n} inferences, {len(set(task))} tasks, decide layer {DL}\n")

print("1) error vs full chunk (first 10 actions, normalized)      mean  median  ratio-to-noise(median)  grip flip")
nb = err[:, V.index("noiseB"), 0]
for j, v in enumerate(V):
    e = err[:, j, 0]
    print(f"   {v:8s} {e.mean():7.4f} {np.median(e):7.4f} {np.median(e) / np.median(nb):10.2f} {err[:, j, 4].mean():16.3f}")


def rank(x):
    r = np.empty(len(x))
    r[np.argsort(x, kind="stable")] = np.arange(len(x))
    return r


def rho(a, b, groups=None):
    if groups is None:
        ra, rb = rank(a), rank(b)
    else:
        ra, rb = np.zeros(len(a)), np.zeros(len(a))
        for g in set(groups):
            k = groups == g
            ra[k], rb[k] = rank(a[k]) / max(k.sum() - 1, 1), rank(b[k]) / max(k.sum() - 1, 1)
    return float(np.corrcoef(ra, rb)[0, 1])


signals = {f"ent_head L{DL}": ent_head[:, DL], f"ent_score L{DL}": ent_score[:, DL],
           "ent_head mean L0-4": ent_head[:, :5].mean(1), "ent_head mean all": ent_head.mean(1),
           "-cover50": -cover[:, 1], f"-img mass L{DL}": -mass[:, DL]}
best = max(range(ent_head.shape[1]), key=lambda l: abs(rho(ent_head[:, l], err[:, V.index("top50"), 0], task)))
signals[f"ent_head L{best} (best layer, in-sample)"] = ent_head[:, best]
print("\n2) Spearman rho(signal, error of top-k pruning); >0 means low signal -> small error (what the gate needs)")
print(f"   {'signal':36s} " + " ".join(f"{'top' + str(k) + ' pooled':>13s} {'within-task':>11s}" for k in (75, 50, 25)))
for name, s in signals.items():
    cells = []
    for k in (75, 50, 25):
        e = err[:, V.index(f"top{k}"), 0]
        cells.append(f"{rho(s, e):13.2f} {rho(s, e, task):11.2f}")
    print(f"   {name:36s} " + " ".join(cells))
print(f"   (reference) rho(noise yardstick, top50 error) pooled {rho(nb, err[:, V.index('top50'), 0]):.2f} "
      f"within-task {rho(nb, err[:, V.index('top50'), 0], task):.2f}")

print("\n3) gate: prune only the X% lowest-signal inferences -> mean top-k error of the pruned ones (lower is better)")
for k in (50, 25):
    e = err[:, V.index(f"top{k}"), 0]
    print(f"   top{k}: random gate (any X) {e.mean():.4f}")
    for name in (f"ent_head L{DL}", f"ent_score L{DL}", "-cover50"):
        s = signals[name]
        row = []
        for X in (25, 50, 75):
            m = int(n * X / 100)
            row.append(f"X={X}%: {e[np.argsort(s)[:m]].mean():.4f} (oracle {np.sort(e)[:m].mean():.4f})")
        print(f"      {name:18s} " + "  ".join(row))

print("\n4) per task: n, entropy (ent_head at decide layer), median error top50 / rand50 / noise")
for t in sorted(set(task)):
    k = task == t
    print(f"   {t:24s} {k.sum():4d}  ent {ent_head[k, DL].mean():.3f}  "
          f"{np.median(err[k, V.index('top50'), 0]):.4f} / {np.median(err[k, V.index('rand50'), 0]):.4f} / {np.median(nb[k]):.4f}")
