"""Summary of ae_attn_entropy.py outputs (eval_logs/vlabench/ae_attn_entropy/*/ae_attn_entropy.npz).
 1. per denoising step (mean over layers, heads, inferences)
 2. per expert layer (mean over steps)
 3. per action position (ent_a2a / ent_a2p / mass_act, mean over steps and layers)
 4. per task, and success vs failed episodes (episode outcome from the jsonl next to each npz)
 5. head spread: per layer, min / max over heads of ent_a2a and ent_a2p
usage: python ae_attn_entropy_analyze.py [root]
"""

import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/vlabench/ae_attn_entropy"
HEAD, POS, TASK, OK = [], [], [], []
for f in sorted(glob.glob(f"{root}/*/ae_attn_entropy.npz")):
    d = np.load(f)
    hm, pm = list(d["head_metrics"]), list(d["pos_metrics"])
    succ = {}
    for line in open(os.path.join(os.path.dirname(f), "test_base_nfe10_noise0.jsonl")):
        r = json.loads(line)
        if "error" not in r:
            succ[(r["task"], r["episode"])] = bool(r["success"])
    HEAD.append(d["head"].astype(np.float32))                          # (N, steps, layers, heads, metrics)
    POS.append(d["pos"].astype(np.float32))                            # (N, steps, layers, H, metrics)
    TASK += list(d["task"])
    OK += [succ.get((t, int(e)), None) for t, e in zip(d["task"], d["ep_i"])]
head, pos, TASK = np.concatenate(HEAD), np.concatenate(POS), np.array(TASK)
N, NS, NL, NH, _ = head.shape
H = pos.shape[3]
print(f"{N} inferences, {len(set(TASK))} tasks, {NS} denoising steps, {NL} expert layers x {NH} heads, H={H}")
print("ent_* normalized by log(#keys): a2a log H, a2p log(768+ntok), a2img log 768, a2txt log ntok, all log(sum)")
cols = ["mass_img", "mass_txt", "mass_act", "ent_a2a", "ent_a2p", "ent_a2img", "ent_a2txt", "ent_all"]
ix = [hm.index(c) for c in cols]


def row(lab, v):
    print(f"{lab:>10s} " + " ".join(f"{x:9.3f}" for x in v))


hdr = "           " + " ".join(f"{c:>9s}" for c in cols)
print("\n1) per denoising step (0 = pure noise)\n" + hdr)
for s in range(NS):
    row(f"step {s}", head[:, s].mean((0, 1, 2))[ix])
print("\n2) per expert layer (mean over steps)\n" + hdr)
for l in range(NL):
    row(f"L{l}", head[:, :, l].mean((0, 1, 2))[ix])
print("\n   per layer, step 0 vs step 9: mass_act / ent_a2a / ent_a2p")
for l in range(NL):
    a, b = head[:, 0, l].mean((0, 1))[ix], head[:, NS - 1, l].mean((0, 1))[ix]
    print(f"   L{l:<2d}  mass_act {a[2]:.3f} -> {b[2]:.3f}   ent_a2a {a[3]:.3f} -> {b[3]:.3f}   "
          f"ent_a2p {a[4]:.3f} -> {b[4]:.3f}")
print("\n3) per action position (mean over steps, layers, heads)")
for k in pm:
    print(f"   {k:9s} " + " ".join(f"{x:.3f}" for x in pos[..., pm.index(k)].mean((0, 1, 2))))
print("\n4) per task\n           " + " ".join(f"{c:>9s}" for c in cols) + "      n  SR(inf)")
for t in sorted(set(TASK)):
    m = TASK == t
    ok = [o for o, mm in zip(OK, m) if mm and o is not None]
    print(f"{t.replace('select_', '')[:10]:>10s} " + " ".join(f"{x:9.3f}" for x in head[m].mean((0, 1, 2, 3))[ix])
          + f"  {m.sum():5d}  {np.mean(ok) if ok else float('nan'):.2f}")
okm = np.array([o is True for o in OK])
fm = np.array([o is False for o in OK])
print(f"\n   success vs failed episodes (inferences: {okm.sum()} / {fm.sum()}), within-task difference averaged over "
      "tasks that have both")
diffs = []
for t in sorted(set(TASK)):
    a, b = (TASK == t) & okm, (TASK == t) & fm
    if a.sum() and b.sum():
        diffs.append(head[a].mean((0, 1, 2, 3))[ix] - head[b].mean((0, 1, 2, 3))[ix])
row("succ-fail", np.mean(diffs, 0))
print(f"   ({len(diffs)} tasks with both outcomes)")
print("\n5) head spread per layer (mean over steps): ent_a2a min/max, ent_a2p min/max, mass_act min/max")
for l in range(NL):
    v = head[:, :, l].mean((0, 1))                                    # (heads, metrics)
    print(f"   L{l:<2d}  a2a {v[:, ix[3]].min():.2f}/{v[:, ix[3]].max():.2f}   a2p {v[:, ix[4]].min():.2f}/"
          f"{v[:, ix[4]].max():.2f}   mass_act {v[:, ix[2]].min():.2f}/{v[:, ix[2]].max():.2f}")
