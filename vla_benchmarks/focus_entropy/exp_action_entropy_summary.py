"""Analysis of exp_action_entropy.py: is the action->action attention entropy a per-position uncertainty signal?

All position-wise comparisons use deviations from the per-position mean over frames (z-scores per position), so a
shared trend along the chunk (e.g. actions further ahead being more spread out) can't create a correlation.
(a) per position: Spearman correlation of ent_a2a / mass_a2a (per expert layer, denoising step, mean over the 4
    noises) with the noise spread (std over 4 noises) of ee_pos / ee_rot / gripper; pooled over frames and positions.
(b) gripper toggle: mean z-score of the signal within +-3 positions of noise A's first gripper sign change.
(c) failed vs held grasp chunks: AUC of the chunk-mean signal (and of the chunk-mean spread).
usage: python exp_action_entropy_summary.py [run_dir]
"""

import json
import sys
from pathlib import Path

import numpy as np

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval_logs/focus_entropy/robocasa_confirm3000")
d = np.load(RUN / "exp_action_entropy" / "rows.npz")
ent, mass, C = d["ent"].mean(1), d["mass"].mean(1), d["chunks"]          # (N, steps, layers, 50), (N, 4, 50, 12)
N, S, L, H = ent.shape
spread = {"pos": C[..., 5:8].std(1).mean(-1), "rot": C[..., 8:11].std(1).mean(-1), "grip": C[..., 11].std(1)}  # (N, 50)


def rank(x):
    return np.argsort(np.argsort(x, axis=None)).reshape(x.shape).astype(float)


def spearman(a, b):
    a, b = rank(a).ravel(), rank(b).ravel()
    return float(np.corrcoef(a, b)[0, 1])


def z(x):  # per-position z-score over frames
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def auc(s, y):
    y = np.asarray(y, bool)
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


res = {"frames": int(N), "grasp_frames": int(d["grasp"].sum()), "failed": int((d["label"] == 1).sum()),
       "held": int((d["label"] == 0).sum()), "with_toggle": int((d["toggle"] >= 0).sum())}
print(json.dumps(res))
zs = {k: z(v) for k, v in spread.items()}
print("\n(0) raw profile along the chunk (mean over frames), last denoising step, positions 0/10/20/30/40/49")
for nm, x in (("ent L0", ent[:, -1, 0]), ("ent L9", ent[:, -1, 9]), ("ent L17", ent[:, -1, 17]),
              ("spread pos", spread["pos"]), ("spread grip", spread["grip"])):
    print(f"  {nm:12s} " + " ".join(f"{x.mean(0)[t]:.4f}" for t in (0, 10, 20, 30, 40, 49)))

print("\n(a) Spearman(signal, noise spread) per position, z-scored per position; best layers shown")
res["a"] = {}
for sig_name, sig in (("ent_a2a", ent), ("mass_a2a", mass)):
    for s in range(S):
        r = np.array([[spearman(z(sig[:, s, l]), zs[k]) for k in zs] for l in range(L)])   # (L, 3)
        res["a"][f"{sig_name}_step{s}"] = r.round(3).tolist()
        best = np.argsort(-np.abs(r[:, 0]))[:3]
        print(f"  {sig_name} step{s}: all-layer mean |r| pos {np.abs(r[:, 0]).mean():.3f} rot {np.abs(r[:, 1]).mean():.3f} "
              f"grip {np.abs(r[:, 2]).mean():.3f}; top layers (pos r): " + ", ".join(f"L{l} {r[l, 0]:+.3f}" for l in best))
# whole-chunk level (between frames): chunk-mean signal vs chunk-mean spread
print("  chunk level (between frames), last step:", ", ".join(
    f"L{l} {spearman(ent[:, -1, l].mean(-1), spread['pos'].mean(-1)):+.2f}" for l in (0, 3, 6, 9, 12, 15, 17)))

print("\n(b) near the gripper toggle (+-3 positions), mean per-position z-score (0 = typical for that position)")
tg = d["toggle"]
near = np.zeros((N, H), bool)
for n in range(N):
    if tg[n] >= 0:
        near[n, max(0, tg[n] - 3):tg[n] + 4] = True
res["b"] = {}
for k in zs:
    res["b"][f"spread_{k}"] = round(float(zs[k][near].mean()), 3)
print("  spread " + " ".join(f"{k} {res['b'][f'spread_{k}']:+.2f}" for k in zs))
zl = np.array([z(ent[:, -1, l])[near].mean() for l in range(L)])
zm = np.array([z(mass[:, -1, l])[near].mean() for l in range(L)])
res["b"]["ent_by_layer"] = zl.round(3).tolist()
res["b"]["mass_by_layer"] = zm.round(3).tolist()
print("  ent_a2a by layer  " + " ".join(f"{x:+.2f}" for x in zl))
print("  mass_a2a by layer " + " ".join(f"{x:+.2f}" for x in zm))
# a random-position control: same count of positions drawn at random in frames with a toggle
rng = np.random.default_rng(0)
ctrl = np.zeros_like(near)
for n in range(N):
    if tg[n] >= 0:
        s0 = rng.integers(0, H - 7)
        ctrl[n, s0:s0 + 7] = True
print(f"  control (random 7-position windows): spread pos {zs['pos'][ctrl].mean():+.2f}, "
      f"ent L9 {z(ent[:, -1, 9])[ctrl].mean():+.2f}")

print("\n(c) failed vs held grasp chunks, AUC of the chunk-mean (failed higher = > 0.5)")
lab = d["label"]
k = lab >= 0
y = lab[k] == 1
res["c"] = {"spread_" + n: round(auc(v[k].mean(-1), y), 3) for n, v in spread.items()}
res["c"]["ent_by_layer"] = [round(auc(ent[k, -1, l].mean(-1), y), 3) for l in range(L)]
res["c"]["mass_by_layer"] = [round(auc(mass[k, -1, l].mean(-1), y), 3) for l in range(L)]
print("  spread " + " ".join(f"{n} {res['c']['spread_' + n]:.2f}" for n in spread))
print("  ent_a2a by layer  " + " ".join(f"{x:.2f}" for x in res["c"]["ent_by_layer"]))
print("  mass_a2a by layer " + " ".join(f"{x:.2f}" for x in res["c"]["mass_by_layer"]))
json.dump(res, open(RUN / "exp_action_entropy" / "summary.json", "w"), indent=1)
