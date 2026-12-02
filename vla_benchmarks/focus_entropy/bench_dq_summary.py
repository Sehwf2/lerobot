"""Summary of run_bench_dq.sh: per benchmark, SR of off / d8 / d5p (paired sign test vs off) and the natural VLM
frame-delta statistics (d8 arm: q on the 8-bit grid; d5p arm: 5-bit pow2 step), all over non-keyframe inferences,
real tokens only (padding and empty cameras excluded).
usage: python bench_dq_summary.py [eval_logs/bench_dq]
"""
import glob
import json
import os
import sys
from math import comb

E = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/bench_dq"
GAP = {"vlabench": 10, "robocasa": 50, "libero_spatial": 10, "libero_object": 10, "libero_goal": 10, "libero_10": 10,
       "libero_10_gap5": 5, "libero_10_gap25": 25, "libero_10_gap50": 50}
ORDER = ["libero_spatial", "libero_object", "libero_goal", "libero_10", "vlabench", "robocasa",
         "libero_10_gap5", "libero_10_gap25", "libero_10_gap50"]


def outcomes(d):
    s = {}
    for f in glob.glob(f"{d}/**/eval_info.json", recursive=True):
        for t in json.load(open(f))["per_task"]:
            for i, x in enumerate(t["metrics"]["successes"]):
                s[(t["task_group"], t["task_id"], i)] = bool(x)
    for f in glob.glob(f"{d}/**/test_*.jsonl", recursive=True):
        for line in open(f):
            r = json.loads(line)
            if "error" not in r:                          # crashed (PhysicsError) episodes excluded, as the evaluator
                s[(r["task"], r["seed"])] = bool(r["success"])
    return s


def stats(d):
    acc, w_tot = {}, 0
    for f in glob.glob(f"{d}/**/vlm_dq_stats.json", recursive=True):
        z = json.load(open(f))
        w = z["inferences"]
        w_tot += w
        for g, v in z.items():
            if isinstance(v, dict):
                for k, x in v.items():
                    a = acc.setdefault(g, {}).setdefault(k, [0.0, 0])
                    a[0] += w * x
                    a[1] += w
    return {g: {k: x / max(n, 1) for k, (x, n) in v.items()} for g, v in acc.items()}, w_tot


def sign_p(a, b):
    k = set(a) & set(b)
    x = sum(a[i] and not b[i] for i in k)
    y = sum(b[i] and not a[i] for i in k)
    m = x + y
    return x, y, (min(1, 2 * sum(comb(m, j) for j in range(min(x, y) + 1)) / 2 ** m) if m else 1.0)


benches = [b for b in ORDER if os.path.isdir(f"{E}/{b}")]
print("success rate (paired vs off = bf16 VLM; action expert bf16 10-step everywhere)")
for b in benches:
    R = {a: outcomes(f"{E}/{b}/{a}") for a in ("off", "d8", "d5p")}
    line = f"  {b:16s} gap {GAP[b]:2d} |"
    for a in ("off", "d8", "d5p"):
        s = R[a]
        if not s:
            line += f" {a} --        |"
            continue
        line += f" {a} {sum(s.values()):3d}/{len(s):3d}={100 * sum(s.values()) / len(s):5.1f}%"
        if a != "off" and R["off"]:
            x, y, p = sign_p(s, R["off"])
            line += f" ({x}/{y} p={p:.2f})"
        line += " |"
    print(line)

for arm, title in (("d8", "natural delta (d8: q on the 8-bit grid of both frames)"),
                   ("d5p", "d5p (5-bit delta, step 2^k)")):
    print(f"\n{title}:  rel_delta=||dX||/||X||  zero  |q|<=1  |q|<=7  |q|<=15  bitcost/8b  rel_err  step/s8  [inferences]")
    for b in benches:
        st, n = stats(f"{E}/{b}/{arm}")
        if not st:
            continue
        for g in ("vision", "proj", "vlm"):
            v, d, e, c = st.get(g, {}), st.get(g + "_d", {}), st.get(g + "_err", {}), st.get(g + "_ch", {})
            if not v:
                continue
            print(f"  {b:16s} {g:6s}  {d.get('rel_delta', float('nan')):.3f}   {v['z0']:.3f}  {v['z2']:.3f}  "
                  f"{v['z4']:.3f}  {v.get('z16', float('nan')):.3f}  {v['bitcost_tiered_rel8']:.3f}  "
                  f"{e.get('rel_err', float('nan')):.4f}  {c.get('mean_step_over_s8', float('nan')):5.1f}  [{n}]")
