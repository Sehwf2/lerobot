"""Paired summary of run_vlm_dq.sh arms (eval_logs/vlm_dq/<arm>/part*) vs the bf16 A3 2-step arm
(eval_logs/a3_quant/bf16, same seed / tasks / noise reseeding), plus delta statistics (episode-weighted mean over parts).
"""
import glob
import json
import os
import sys
from math import comb

E = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/vlm_dq"
ARMS = sorted(os.path.basename(d) for d in glob.glob(f"{E}/*") if glob.glob(f"{d}/part*/eval_info.json"))
REFS = {"bf16": "eval_logs/a3_quant/bf16", "ae_j2r4": "eval_logs/a3_quant/j2r4"}
LABEL = {"ae_j2r4": "VLM bf16, AE J2/R4 (ref)", "d4g": "d4g delta 4-bit saturating", "d4a": "d4a delta 4-bit adaptive step",
         "d2a": "d2a delta 2-bit adaptive step", "d4p": "d4p d4a, step = 2^k (shift)", "d4c": "d4c d4a, step = c_i*2^k", "d5p": "d5p 5-bit delta, step = 2^k", "d4h": "d4h 4-bit, step {1,1.5}*2^k", "d2g": "d2g delta 2-bit saturating", "bf16": "all bf16 (ref)", "a8": "a8  dense 8-bit act", "d8": "d8  delta, 8-bit grid",
         "d4": "d4  delta capped 4-bit", "d2": "d2  delta capped 2-bit"}


def load(d):
    s = {}
    for f in glob.glob(f"{d}/part*/eval_info.json"):
        for t in json.load(open(f))["per_task"]:
            for i, x in enumerate(t["metrics"]["successes"]):
                s[(t["task_group"], i)] = bool(x)
    return s


R = {**{r: load(d) for r, d in REFS.items()}, **{a: load(f"{E}/{a}") for a in ARMS}}
b = R["bf16"]
for a in list(REFS) + ARMS:
    s = R[a]
    line = f"{LABEL[a]:26s} {sum(s.values()):3d}/{len(s):3d} = {100 * sum(s.values()) / max(len(s), 1):5.1f}%"
    if a != "bf16" and s and b:
        r2 = R["ae_j2r4"]; k2 = set(s) & set(r2)
        x2 = sum(s[i] and not r2[i] for i in k2); y2 = sum(r2[i] and not s[i] for i in k2); m2 = x2 + y2
        p2 = min(1, 2 * sum(comb(m2, j) for j in range(min(x2, y2) + 1)) / 2 ** m2) if m2 else 1
        k = set(s) & set(b)
        x = sum(s[i] and not b[i] for i in k); y = sum(b[i] and not s[i] for i in k); m = x + y
        p = min(1, 2 * sum(comb(m, j) for j in range(min(x, y) + 1)) / 2 ** m) if m else 1
        line += f"   vs all-bf16: {x}/{y} p={p:.3f}"
        if a != "ae_j2r4":
            line += f" | vs VLM-bf16+AE-J2R4: {x2}/{y2} p={p2:.3f}"
    print(line)

print("\ndelta stats (non-keyframe inferences; vlm over real tokens):  zero  |q|<=1  |q|<=7  clipped  tiered-bit-cost/8b  rel-err")
for a in ARMS:
    acc = {}
    for f in glob.glob(f"{E}/{a}/part*/vlm_dq_stats.json"):
        z = json.load(open(f))
        w = z["inferences"]
        for g, v in z.items():
            if isinstance(v, dict):
                for k, x in v.items():
                    acc.setdefault(g, {}).setdefault(k, [0, 0])
                    acc[g][k][0] += w * x; acc[g][k][1] += w
    for g in ("vision", "proj", "vlm"):
        v = {k: x / max(n, 1) for k, (x, n) in acc.get(g, {}).items()}
        e = {k: x / max(n, 1) for k, (x, n) in acc.get(g + "_err", {}).items()}
        c = {k: x / max(n, 1) for k, (x, n) in acc.get(g + "_ch", {}).items()}
        if c:
            e["rel_err"] = e.get("rel_err", float("nan")); g_note = f"  step/s8 {c['mean_step_over_s8']:.1f}"
        else:
            g_note = ""
        if v or e:
            print(f"  {a:3s} {g:7s} " + (f"{v['z0']:.3f}  {v['z2']:.3f}  {v['z4']:.3f}  {v['clip']:.3f}  {v['bitcost_tiered_rel8']:.3f}"
                                        if v else " " * 38) + f"   {e.get('rel_err', float('nan')):.4f}{g_note}")

tasks = sorted({t for s in R.values() for t, _ in s})
print("\nper task: " + " | ".join(list(REFS) + ARMS))
for t in tasks:
    print(f"  {t:28s} " + " ".join(f"{sum(v for (tt, _), v in R[a].items() if tt == t):3d}" for a in list(REFS) + ARMS))
