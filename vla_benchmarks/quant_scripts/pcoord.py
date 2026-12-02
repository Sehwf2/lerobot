"""Action-error search over BCQ alpha-selection rules (CPU coordinator for pworker.py).

J(config) = 0.5 e(2-bit) + 0.3 e(3-bit) + 0.2 e(4-bit), all steps at that width, measured on the calibration set.
1) global: every cell uses the same rule, rule in {mse, B_p4 .. B_p16}.
2) per cell (module group x depth block, 36 cells): coordinate descent from the best global rule, trying every
   other Lp rule for one cell at a time, accepting only measured improvements; two sweeps.
3) final on the evaluation set: searched vs best global vs B_p8 vs r175 vs r2, widths 4/3/2 and 2222222224.
Usage: pcoord.py <n_workers>
"""

import json
import sys
import time
import uuid
from pathlib import Path

NW = int(sys.argv[1])
ROOT = Path("eval_logs/quant10")
LP = ["mse", "B_p4", "B_p6", "B_p8", "B_p12", "B_p16"]
CELLS = [f"{g}|{b}" for g in ["q", "kv", "o", "gate", "up", "down"] for b in range(6)]
W = {2: 0.5, 3: 0.3, 4: 0.2}
rr = {"i": 0}


def run(jobs):
    """jobs: list of (cellrule, default, bits, set). Returns errors."""
    ids = []
    for cellrule, default, bits, which in jobs:
        jid = uuid.uuid4().hex[:10]
        d = ROOT / "jobs" / f"w{rr['i'] % NW}"
        rr["i"] += 1
        tmp = d / f".{jid}.tmp"
        tmp.write_text(json.dumps({"id": jid, "cellrule": cellrule, "default": default, "bits": bits, "set": which}))
        tmp.rename(d / f"{jid}.json")
        ids.append(jid)
    out = []
    for jid in ids:
        f = ROOT / "results" / f"{jid}.json"
        while not f.exists():
            time.sleep(0.2)
        out.append(json.loads(f.read_text())["err"])
    return out


def J_many(configs, which="cal"):
    jobs = [(cr, df, [b] * 10, which) for cr, df in configs for b in (2, 3, 4)]
    errs = run(jobs)
    return [sum(W[b] * errs[3 * i + k] for k, b in enumerate((2, 3, 4))) for i in range(len(configs))]


log = {"global": {}, "rounds": []}
logf = ROOT / "search.json"
gj = J_many([({}, r) for r in LP])
for r, j in zip(LP, gj):
    log["global"][r] = j
    print(f"global {r:6s} J_cal={j:.4f}", flush=True)
best_rule = min(log["global"], key=log["global"].get)
cellrule = {c: best_rule for c in CELLS}
bestJ = log["global"][best_rule]
logf.write_text(json.dumps(log, indent=1))
for sweep in range(2):
    improved = False
    for c in CELLS:
        alts = [r for r in LP if r != cellrule[c]]
        cands = []
        for r in alts:
            cr = dict(cellrule)
            cr[c] = r
            cands.append(cr)
        js = J_many([(cr, best_rule) for cr in cands])
        k = min(range(len(js)), key=lambda i: js[i])
        if js[k] < bestJ:
            cellrule, bestJ, improved = cands[k], js[k], True
            log["rounds"].append({"sweep": sweep, "cell": c, "rule": alts[k], "J_cal": bestJ})
            print(f"sweep {sweep} cell {c:7s} -> {alts[k]:6s} J_cal={bestJ:.4f}", flush=True)
        logf.write_text(json.dumps(log, indent=1))
    if not improved:
        break
log["cellrule"] = cellrule
final_cfgs = {"searched": (cellrule, best_rule), f"global_{best_rule}": ({}, best_rule), "B_p8": ({}, "B_p8"),
              "r175": ({}, "r175"), "r2": ({}, "r2")}
log["final"] = {}
for name, (cr, df) in final_cfgs.items():
    errs = run([(cr, df, [b] * 10, "eval") for b in (4, 3, 2)] + [(cr, df, [2] * 9 + [4], "eval")])
    row = {"4bit": errs[0], "3bit": errs[1], "2bit": errs[2], "2222222224": errs[3],
           "J": W[4] * errs[0] + W[3] * errs[1] + W[2] * errs[2]}
    log["final"][name] = row
    print(f"[eval] {name:14s} 4b={row['4bit']:.4f} 3b={row['3bit']:.4f} 2b={row['2bit']:.4f} sched2.2={row['2222222224']:.4f} J={row['J']:.4f}", flush=True)
    logf.write_text(json.dumps(log, indent=1))
(ROOT / "STOP").write_text("1")
print("done", flush=True)
