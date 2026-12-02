"""Paired summary of run_a3_quant.sh arms (eval_logs/a3_quant/<arm>/part*/eval_info.json); sign test vs bf16."""
import glob
import json
from math import comb

E = "eval_logs/a3_quant"
ARMS = ["bf16", "all2", "j2r4", "all4"]
LABEL = {"bf16": "bf16 (Jump, Refine)", "all2": "2-bit both", "j2r4": "Jump 2-bit / Refine 4-bit", "all4": "4-bit both"}


def load(a):
    s = {}
    for f in glob.glob(f"{E}/{a}/part*/eval_info.json"):
        for t in json.load(open(f))["per_task"]:
            for i, x in enumerate(t["metrics"]["successes"]):
                s[(t["task_group"], i)] = bool(x)
    return s


R = {a: load(a) for a in ARMS}
b = R["bf16"]
for a in ARMS:
    s = R[a]
    line = f"{LABEL[a]:28s} {sum(s.values()):3d}/{len(s):3d} = {100 * sum(s.values()) / max(len(s), 1):5.1f}%"
    if a != "bf16" and s and b:
        k = set(s) & set(b)
        x = sum(s[i] and not b[i] for i in k); y = sum(b[i] and not s[i] for i in k); m = x + y
        p = min(1, 2 * sum(comb(m, j) for j in range(min(x, y) + 1)) / 2 ** m) if m else 1
        line += f"   paired n={len(k)}: {100 * sum(s[i] for i in k) / len(k):.1f} vs bf16 {100 * sum(b[i] for i in k) / len(k):.1f}, only-arm {x} / only-bf16 {y}, p={p:.3f}"
    print(line)
tasks = sorted({t for s in R.values() for t, _ in s})
print("\nper task: " + " | ".join(ARMS))
for t in tasks:
    print(f"  {t:28s} " + " ".join(f"{sum(v for (tt, _), v in R[a].items() if tt == t):3d}" for a in ARMS))
