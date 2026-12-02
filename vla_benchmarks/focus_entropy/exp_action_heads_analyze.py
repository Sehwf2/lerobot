"""Per-head action->action attention entropy: which expert heads track which action dims, and do the gripper heads warn
before a failed grasp better than the head mean?

Data: exp_action_entropy_heads.py rows (ent: frames x 18 layers x 8 heads x 50 positions, last denoising step, mean over
4 noises; chunks: 4 noises x 50 x 12 env-order actions).
Step 1 (roles, on the selection set confirm3000, all frames, no failure labels used): for every head, within-chunk
  Spearman correlation over the 50 positions between its entropy and the noise spread (std over the 4 noises) of
  ee_pos / ee_rot / gripper (both z-scored per position over frames first, so shared trends along the chunk don't
  count). A head belongs to the dim with the largest |r| if that |r| >= 0.25; its sign is kept (sign * entropy is
  'higher = more uncertain'). Role stability: correlation of the 144 x 3 r-map with the other datasets' maps.
Step 2 (features, fixed in advance): per group (grip / pos / rot heads) the mean of sign * z-scored entropy over
  its heads, averaged over positions in three windows: all 50, the toggle window (first gripper sign change of noise
  A +-5, all positions if none) and before the toggle (positions < toggle - 5, all if none).
  Primary hypothesis, fixed before looking: grip heads x toggle window.
Step 3: failed vs held grasp-chunk AUC [95 % bootstrap CI] / within-task AUC on every dataset; baseline = head-mean
  entropy of layer 17 (exp_action_entropy_validate.py). Plus a data-driven check: the 5 single heads with the best
  failure AUC on confirm3000 (signed so failed > held there), averaged, tested unchanged on the other datasets.
usage: python exp_action_heads_analyze.py   (CPU)
"""

import json

import numpy as np

E = "eval_logs/focus_entropy"
SEL = "robocasa_confirm3000"
OTHERS = ["robocasa_mixed20", "robocasa_atomic_seen"]
DIMS = {"pos": slice(5, 8), "rot": slice(8, 11), "grip": slice(11, 12)}
THR = 0.25
rng = np.random.default_rng(0)


def auc(s, y):
    y = np.asarray(y, bool)
    r = np.argsort(np.argsort(s)) + 1
    return float((r[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def stats(s, y, task):
    bs = []
    for _ in range(2000):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].sum() < len(i):
            bs.append(auc(s[i], y[i]))
    num = den = 0.0
    for t in np.unique(task):
        m = task == t
        p, q = int(y[m].sum()), int((~y[m]).sum())
        if p and q:
            num += auc(s[m], y[m]) * p * q
            den += p * q
    return auc(s, y), np.percentile(bs, [2.5, 97.5]), num / den


def zpos(x):  # z-score per position (last axis) over frames (first axis)
    return (x - x.mean(0)) / (x.std(0) + 1e-9)


def ranks_last(x):
    return np.argsort(np.argsort(x, -1), -1).astype(float)


def within_corr(a, b):  # a (N, ..., 50), b (N, 50): mean over frames of Spearman over positions
    ra, rb = ranks_last(a), ranks_last(b)
    ra -= ra.mean(-1, keepdims=True); rb -= rb.mean(-1, keepdims=True)
    rb = rb.reshape(rb.shape[0], *([1] * (ra.ndim - 2)), rb.shape[-1])
    r = (ra * rb).sum(-1) / np.sqrt((ra ** 2).sum(-1) * (rb ** 2).sum(-1) + 1e-12)
    return r.mean(0)


def load(name):
    d = np.load(f"{E}/{name}/exp_action_entropy/rows_heads.npz")
    C = d["chunks"]
    sp = {k: C[..., sl].std(1).mean(-1) for k, sl in DIMS.items()}              # (N, 50)
    ent = d["ent"]                                                               # (N, 18, 8, 50)
    zent = zpos(ent)
    rmap = np.stack([within_corr(zent, zpos(sp[k])) for k in DIMS], -1)         # (18, 8, 3)
    return {"ent": ent, "zent": zent, "rmap": rmap, "toggle": d["toggle"], "y": d["label"], "task": d["task"]}


D = {n: load(n) for n in [SEL] + OTHERS}
R = D[SEL]["rmap"]
best = np.abs(R).argmax(-1)
role = {k: [] for k in DIMS}
for l in range(R.shape[0]):
    for h in range(R.shape[1]):
        j = best[l, h]
        if abs(R[l, h, j]) >= THR:
            role[list(DIMS)[j]].append((l, h, float(np.sign(R[l, h, j]))))
print("step 1: head roles on confirm3000 (|within-chunk r| >= 0.25), (layer, head, sign)")
for k, v in role.items():
    print(f"  {k:4s} {len(v):3d} heads: " + " ".join(f"L{l}h{h}{'+' if s > 0 else '-'}" for l, h, s in v[:24])
          + (" ..." if len(v) > 24 else ""))
for n in OTHERS:
    print(f"  role map stability vs {n}: r = {np.corrcoef(R.ravel(), D[n]['rmap'].ravel())[0, 1]:+.2f}; "
          "per dim " + " ".join(f"{k} {np.corrcoef(R[..., j].ravel(), D[n]['rmap'][..., j].ravel())[0, 1]:+.2f}"
                                for j, k in enumerate(DIMS)))
print("  strongest |r| per dim: " + " ".join(f"{k} {np.abs(R[..., j]).max():.2f}" for j, k in enumerate(DIMS)))


def windows(tg):
    H = 50
    m_all = np.ones((len(tg), H), bool)
    m_tog, m_pre = m_all.copy(), m_all.copy()
    for n, t in enumerate(tg):
        if t >= 0:
            m_tog[n] = False; m_tog[n, max(0, t - 5):t + 6] = True
            if t - 5 > 0:
                m_pre[n] = False; m_pre[n, :t - 5] = True
    return {"all": m_all, "toggle": m_tog, "pre": m_pre}


def group_feat(x, heads, mask):
    g = np.mean([s * x["zent"][:, l, h] for l, h, s in heads], 0)              # (N, 50)
    return (g * mask).sum(-1) / mask.sum(-1)


res = {"roles": {k: [[l, h, s] for l, h, s in v] for k, v in role.items()}}
print("\nstep 3: failed vs held grasp chunks, AUC [95% CI] / within-task   (* = primary hypothesis)")
feats = {"baseline L17 head-mean": lambda x, k: x["ent"][k, 17].mean((1, 2))}
for g in DIMS:
    if role[g]:
        for w in ("all", "toggle", "pre"):
            feats[f"{g} heads x {w}{' *' if (g, w) == ('grip', 'toggle') else ''}"] = (
                lambda x, k, g=g, w=w: group_feat(x, role[g], windows(x["toggle"])[w])[k])
# data-driven: top 5 single heads by failure AUC on the selection set (whole-chunk mean), signed
xs = D[SEL]; ks = xs["y"] >= 0; ys = xs["y"][ks] == 1
ha = np.array([[auc(xs["ent"][ks, l, h].mean(-1), ys) for h in range(8)] for l in range(18)])
top = np.argsort(-np.abs(ha - 0.5).ravel())[:5]
top = [(int(i // 8), int(i % 8), 1.0 if ha.ravel()[i] > 0.5 else -1.0) for i in top]
print("  top-5 heads on confirm3000 (AUC): " + ", ".join(f"L{l}h{h} {ha[l, h]:.2f}" for l, h, _ in top))
feats["top-5 heads (picked on confirm3000)"] = lambda x, k: group_feat(x, top, windows(x["toggle"])["all"])[k]
for name, fn in feats.items():
    row = []
    for n, x in D.items():
        k = x["y"] >= 0
        a, ci, wt = stats(fn(x, k), x["y"][k] == 1, x["task"][k])
        res[f"{name}/{n}"] = {"auc": round(a, 3), "ci95": ci.round(2).tolist(), "within_task": round(wt, 3)}
        row.append(f"{n.replace('robocasa_', ''):11s} {a:.2f} [{ci[0]:.2f},{ci[1]:.2f}] / {wt:.2f}")
    print(f"  {name:38s} " + " | ".join(row))
json.dump(res, open(f"{E}/exp_action_heads.json", "w"), indent=1)
