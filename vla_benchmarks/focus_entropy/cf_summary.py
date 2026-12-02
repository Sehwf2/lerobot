"""Summarize cf_diagnose.py results: which branch rescues failures at risky moments, and which breaks successes.

usage: python cf_summary.py <dir with gpu*/cf_results.jsonl>
"""

import glob
import json
import os
import sys
from collections import defaultdict
from math import comb

rows = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*", "cf_results.jsonl"))):
    rows += [json.loads(line) for line in open(f)]
bp = [r for r in rows if r.get("branches")]
nob = [r for r in rows if not r.get("branches")]
print(f"{len(rows)} episodes: {len(bp)} with a risky branch point, {len(nob)} without "
      f"(their success {sum(r['success_no_branch'] for r in nob)}/{len(nob)})")
names = list(bp[0]["branches"]) if bp else []
fail = [r for r in bp if not r["branches"]["orig"]["success"]]
succ = [r for r in bp if r["branches"]["orig"]["success"]]
print(f"orig at branch points: success {len(succ)}/{len(bp)}")


def sign_p(b, c):
    m = b + c
    return min(1.0, 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m) if m else 1.0


print(f"\n{'branch':12s} {'success':>9s} {'rescued (orig failed)':>22s} {'broken (orig succeeded)':>24s} {'p vs orig':>9s}")
out = {"branch_points": len(bp), "orig_success": len(succ), "branches": {}}
for n in names:
    k = sum(r["branches"][n]["success"] for r in bp)
    resc = sum(r["branches"][n]["success"] for r in fail)
    brok = sum(not r["branches"][n]["success"] for r in succ)
    p = sign_p(resc, brok)
    out["branches"][n] = {"success": k, "rescued": resc, "broken": brok, "p_vs_orig": round(p, 4)}
    print(f"{n:12s} {k:4d}/{len(bp):<4d} {resc:10d}/{len(fail):<11d} {brok:12d}/{len(succ):<11d} {p:9.3f}")
res = [n for n in names if n.startswith("resample")]
if res:
    any_r = sum(any(r["branches"][n]["success"] for n in res) for r in fail)
    all_r = sum(all(not r["branches"][n]["success"] for n in res) for r in fail)
    print(f"\norig-failed points: at least one of {len(res)} resamples succeeds {any_r}/{len(fail)}; "
          f"all resamples fail {all_r}/{len(fail)}")
    out["fail_points_any_resample_success"] = any_r
by_task = defaultdict(lambda: defaultdict(int))
for r in bp:
    by_task[r["task"]]["n"] += 1
    for n in names:
        by_task[r["task"]][n] += r["branches"][n]["success"]
print("\nper task (successes per branch):")
for t, d in sorted(by_task.items()):
    print(f"  {t:28s} n={d['n']:2d} " + " ".join(f"{n}:{d[n]}" for n in names))
fg = {n: sum(r["branches"][n]["failed_grasps"] for r in bp) for n in names}
print("\nfailed grasps in the first 150 steps after the branch point (sum):", fg)
json.dump(out, open(os.path.join(sys.argv[1], "cf_summary.json"), "w"), indent=1)
