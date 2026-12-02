"""Summary of run_groot_dq.sh: SR per arm x LIBERO suite (paired sign test vs off4 = bf16 4-step, same noise per
episode) and the delta statistics of the d5p arms.  usage: python groot_dq_summary.py [eval_logs/groot/libero]"""
import glob
import json
import os
import sys
from math import comb

E = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/groot/libero"
SU = ["libero_spatial", "libero_object", "libero_goal", "libero_10"]
ARMS = ["bf16", "off4", "d5p", "cam4", "cam2", "v4p", "v3p", "tb35", "tb25", "ae_all4", "ae_all2", "ae_2224", "a3_bf16", "a3_j2r4", "d5p_j2r4", "d5p_2224"]
DESC = {"bf16": "lerobot-eval as is (unseeded)", "off4": "bf16, 4-step (reference)", "d5p": "VLM d5p, AE bf16 4-step",
        "cam4": "vis front 4b / wrist 8b, LLM d5p", "cam2": "vis front 2b / wrist 8b, LLM d5p",
        "v4p": "vis uniform 4b, LLM d5p", "v3p": "vis uniform 3b, LLM d5p",
        "tb35": "vis token x blk32 (~3.3b), LLM d5p", "tb25": "vis token x blk32 (~2.5b), LLM d5p",
        "ae_all4": "AE 4-bit all 4 steps", "ae_all2": "AE 2-bit all 4 steps", "ae_2224": "AE 2,2,2,4-bit",
        "a3_bf16": "A3 2-step, AE bf16", "a3_j2r4": "A3 2-step, AE J2/R4", "d5p_j2r4": "VLM d5p + A3 J2/R4",
        "d5p_2224": "VLM d5p + AE 2,2,2,4"}


def outcomes(d):
    s = {}
    for f in glob.glob(f"{d}/**/eval_info.json", recursive=True):
        for t in json.load(open(f))["per_task"]:
            for i, x in enumerate(t["metrics"]["successes"]):
                s[(t["task_group"], t["task_id"], i)] = bool(x)
    return s


def sign_p(a, b):
    k = set(a) & set(b)
    x = sum(a[i] and not b[i] for i in k)
    y = sum(b[i] and not a[i] for i in k)
    m = x + y
    return x, y, (min(1, 2 * sum(comb(m, j) for j in range(min(x, y) + 1)) / 2 ** m) if m else 1.0)


R = {a: {su: outcomes(f"{E}/{a}/{su}") for su in SU} for a in ARMS if os.path.isdir(f"{E}/{a}")}
print(f"{'arm':10s} {'':30s} " + " ".join(f"{s[7:]:>9s}" for s in SU) + "      all   vs off4")
for a, per in R.items():
    allr = {k: v for su in SU for k, v in per[su].items()}
    cells = " ".join(f"{100 * sum(per[su].values()) / len(per[su]):8.0f}%" if per[su] else "       --" for su in SU)
    line = f"{a:10s} {DESC[a]:30s} {cells}  {100 * sum(allr.values()) / max(len(allr), 1):5.1f}% [{len(allr)}]"
    if a not in ("off4", "bf16") and "off4" in R:
        ref = {k: v for su in SU for k, v in R["off4"][su].items()}
        x, y, p = sign_p(allr, ref)
        line += f"  {x}/{y} p={p:.2f}"
    print(line)

print("\ndelta stats (d5p arms, non-keyframe inferences): zero |q|<=1 |q|<=7 bitcost/8b rel_delta rel_err step/s8")
for a in ("d5p", "cam4", "cam2", "v4p", "v3p", "d5p_j2r4", "d5p_2224"):
    for su in SU:
        f = f"{E}/{a}/{su}/vlm_dq_stats.json"
        if not os.path.exists(f):
            continue
        z = json.load(open(f))
        for g in [k for k in z if isinstance(z[k], dict) and "z0" in z[k]]:
            if True:
                v = z[g]
                print(f"  {a:9s} {su:15s} {g:6s} {v['z0']:.3f} {v['z2']:.3f} {v['z4']:.3f} "
                      f"{v['bitcost_tiered_rel8']:.3f}  {z[g + '_d']['rel_delta']:.3f}  {z[g + '_err']['rel_err']:.4f}"
                      f"  {z[g + '_ch']['mean_step_over_s8']:5.1f}  [{z['inferences']}]")

print("\ntoken x block arms: group avg_bits front/wrist bits  w0 w2 w3 w4 w5 w6 w8  clip  rel_err")
for a in ("tb35", "tb25"):
    for su in SU:
        f = f"{E}/{a}/{su}/vlm_dq_stats.json"
        if not os.path.exists(f):
            continue
        z = json.load(open(f))
        for g in ("vision", "proj"):
            if g + "_tb" in z:
                v, cm = z[g + "_tb"], z[g + "_tb_cam"]
                print(f"  {a:5s} {su:15s} {g:6s} {v['avg_bits']:.2f}  {cm['front_bits']:.2f}/{cm['wrist_bits']:.2f}  "
                      + " ".join(f"{v[f'w{w}']:.2f}" for w in (0, 2, 3, 4, 5, 6, 8))
                      + f"  {v['clip']:.4f}  {z[g + '_err']['rel_err']:.3f}")
