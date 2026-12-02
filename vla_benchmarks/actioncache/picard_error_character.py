"""Character of Picard errors vs natural sampling variability, from picard_shadow3.py logs (no GPU needed).

Compared against the sequential chunk `seq` of the same observation and noise, for c in {alt (other noise), Picard
onestep K = 1..10, zero-init K = 10}, over the 10 executed actions:
  1 err_pos_mm / err_rot / err_grip   mean |c - seq|: position in mm (post-processed, absolute targets), rotation
                                      (rad), gripper (raw post value); err_norm = normalized 7-dim mean (old metric)
  2 toward_ahat                       lambda = <c - seq, ahat - seq> / |ahat - seq|^2 (normalized, 10 x 7 flattened):
                                      0 = no pull toward the onestep "mean" estimate, 1 = sits on ahat
    cos_ahat                          cosine between (c - seq) and (ahat - seq)
  3 path_ratio                        position path length over the 10 actions, c / seq (< 1: smaller motion)
    reach_ratio                       |p_9 - p_0| of c / of seq
  4 grip_flip                         fraction of the 10 actions whose open/closed state (>= 0.1) differs from seq
  5 persist_cos                       cosine of (c - seq) between consecutive inferences of the same episode
                                      (> 0: the deviation keeps the same direction -> can accumulate in closed loop)
usage: python picard_error_character.py <dir with shard*/picard_shadow3.npz>
"""

import glob
import json
import sys
from pathlib import Path

import numpy as np

root = Path(sys.argv[1])
D = {}
for f in sorted(glob.glob(str(root / "shard*" / "picard_shadow3.npz"))):
    d = np.load(f)
    off = max(D["episode"]) + 1 if D else 0
    for k in d.files:
        v = d[k] + off if k == "episode" else d[k]
        D[k] = np.concatenate([D[k], v]) if k in D else v
E = 10
n = len(D["episode"])
nseq, pseq = D["n_seq"][:, 0, :E], D["p_seq"][:, 0, :E]           # (n, 10, 7)
nah = D["n_ahat"][:, 0, :E]
cands = {"alt": (D["n_alt"][:, 0, :E], D["p_alt"][:, 0, :E])}
for k in range(10):
    cands[f"K{k + 1}"] = (D["n_pk"][:, k, :E], D["p_pk"][:, k, :E])
cands["zeroK10"] = (D["n_z10"][:, 0, :E], D["p_z10"][:, 0, :E])


def path(p):
    return np.linalg.norm(np.diff(p[..., :3], axis=1), axis=-1).sum(1)


same_next = (D["episode"][1:] == D["episode"][:-1]) & (D["idx_in_episode"][1:] == D["idx_in_episode"][:-1] + 1)
res = {"inferences": int(n), "episodes": int(len(set(D["episode"].tolist())))}
hdr = f"{'':8s} {'norm':>6s} {'pos_mm':>7s} {'rot':>6s} {'grip':>6s} {'λ_ahat':>7s} {'cos':>6s} {'path':>6s} {'reach':>6s} {'flip%':>6s} {'persist':>7s}"
print(f"{n} inferences, {res['episodes']} episodes\n" + hdr)
for name, (nc, pc) in cands.items():
    dn, dp = nc - nseq, pc - pseq
    ref = (nah - nseq).reshape(n, -1)
    e = dn.reshape(n, -1)
    lam = (e * ref).sum(1) / np.maximum((ref * ref).sum(1), 1e-12)
    cos = (e * ref).sum(1) / np.maximum(np.linalg.norm(e, axis=1) * np.linalg.norm(ref, axis=1), 1e-12)
    pr = path(pc) / np.maximum(path(pseq), 1e-9)
    rr = np.linalg.norm(pc[:, -1, :3] - pc[:, 0, :3], axis=1) / np.maximum(
        np.linalg.norm(pseq[:, -1, :3] - pseq[:, 0, :3], axis=1), 1e-9)
    flip = ((pc[..., 6] >= 0.1) != (pseq[..., 6] >= 0.1)).mean(1)
    en = e / np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
    pers = (en[1:] * en[:-1]).sum(1)[same_next]
    r = {"err_norm": float(np.abs(dn).mean()), "err_pos_mm": float(np.abs(dp[..., :3]).mean() * 1e3),
         "err_rot": float(np.abs(dp[..., 3:6]).mean()), "err_grip": float(np.abs(dp[..., 6]).mean()),
         "toward_ahat_median": float(np.median(lam)), "cos_ahat_median": float(np.median(cos)),
         "path_ratio_median": float(np.median(pr)), "reach_ratio_median": float(np.median(rr)),
         "grip_flip_pct": float(flip.mean() * 100), "persist_cos_mean": float(pers.mean())}
    res[name] = {k: round(v, 4) for k, v in r.items()}
    print(f"{name:8s} {r['err_norm']:6.3f} {r['err_pos_mm']:7.2f} {r['err_rot']:6.3f} {r['err_grip']:6.3f} "
          f"{r['toward_ahat_median']:7.3f} {r['cos_ahat_median']:6.3f} {r['path_ratio_median']:6.3f} "
          f"{r['reach_ratio_median']:6.3f} {r['grip_flip_pct']:6.2f} {r['persist_cos_mean']:7.3f}")
json.dump(res, open(root / "error_character.json", "w"), indent=1)
