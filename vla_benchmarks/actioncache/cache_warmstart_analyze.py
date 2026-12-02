"""Summarize cache_warmstart.py shadow runs.
usage: vla_benchmarks/vlabench/.venv/bin/python vla_benchmarks/actioncache/cache_warmstart_analyze.py \
           <shadow_dir> <rec_dir>      (shadow_dir/s*/cw_shadow.npz + cw_record.pt, rec_dir/s*/cw_record.pt = cache)
Prints / writes <shadow_dir>/summary.json:
  per init: mean / p90 err after k = 0..KMAX Picard iterations; K at which the online stop rule (conv <= tol) fires
            and the err there; for nn_*: same-task hit rate, err vs similarity quartile.
Forward cost per inference (sequential-depth, one Picard iteration = one batch-10 forward):
  zero K, onestep 1 + K, prev / nn_* K (+ key projection + search, not counted).
"""

import glob
import json
import os
import sys

import numpy as np
import torch

SH, REC = sys.argv[1], sys.argv[2]
TOLS = (0.05, 0.02, 0.01)
ERR_OK = (0.02, 0.01, 0.005)

rec_files = [os.path.join(REC, f"s{i}", "cw_record.pt") for i in range(4)]
cache_task = []
for f in rec_files:                                       # same order as cache_warmstart.load_cache (--cw_all)
    cache_task += [e["task"] for e in torch.load(f, weights_only=False)]

E, C, S, SRC, QT = [], [], [], [], []
for d in sorted(glob.glob(os.path.join(SH, "s*"))):
    z = np.load(os.path.join(d, "cw_shadow.npz"))
    recs = torch.load(os.path.join(d, "cw_record.pt"), weights_only=False)
    assert len(recs) == len(z["err"])
    E.append(z["err"]); C.append(z["conv"]); S.append(z["sim"]); SRC.append(z["nn_src"])
    QT += [r["task"] for r in recs]
    inits, keys = list(z["inits"]), list(z["keys"])
E, C, S, SRC = map(np.concatenate, (E, C, S, SRC))
QT = np.array(QT)
n, _, K1 = E.shape
print(f"{n} inferences, inits {inits}")
out = {"n": int(n), "init": {}}
for j, name in enumerate(inits):
    e, c = E[:, j], C[:, j]
    ok = ~np.isnan(e[:, 1])
    r = {"n": int(ok.sum()), "mean_err_k": np.round(np.nanmean(e[ok], 0), 4).tolist(),
         "p90_err_k": np.round(np.nanpercentile(e[ok], 90, 0), 4).tolist()}
    for tol in TOLS:                                      # online rule: first k with conv <= tol (else KMAX)
        kk = np.array([next((k for k in range(1, K1) if c[i, k] <= tol), K1 - 1) for i in np.where(ok)[0]])
        ee = e[np.where(ok)[0], kk]
        r[f"tol{tol}"] = {"mean_K": round(float(kk.mean()), 2), "mean_err": round(float(ee.mean()), 4),
                          "p90_err": round(float(np.percentile(ee, 90)), 4)}
    for th in ERR_OK:                                     # oracle K: first k with err <= th
        kk = np.array([next((k for k in range(1, K1) if e[i, k] <= th), K1) for i in np.where(ok)[0]])
        r[f"oracleK_err{th}"] = round(float(kk.mean()), 2)
    if name.startswith("nn_"):
        ki = keys.index(name[3:])
        same = np.array([cache_task[s] == q for s, q in zip(SRC[:, ki], QT)])
        sim = S[:, ki]
        qs = np.quantile(sim, [0, .25, .5, .75, 1])
        r["same_task_rate"] = round(float(same.mean()), 3)
        r["sim_quartiles"] = np.round(qs, 4).tolist()
        r["err_k1_by_sim_quartile"] = [round(float(np.nanmean(e[(sim >= a) & (sim <= b), 1])), 4)
                                       for a, b in zip(qs[:-1], qs[1:])]
        r["err_k2_by_sim_quartile"] = [round(float(np.nanmean(e[(sim >= a) & (sim <= b), 2])), 4)
                                       for a, b in zip(qs[:-1], qs[1:])]
    out["init"][name] = r
    print(f"\n{name} (n={r['n']})\n  mean err k=0..{K1 - 1}: {r['mean_err_k']}\n  p90  err: {r['p90_err_k']}")
    for tol in TOLS:
        print(f"  stop conv<={tol}: K {r[f'tol{tol}']['mean_K']}  err {r[f'tol{tol}']['mean_err']}"
              f"  p90 {r[f'tol{tol}']['p90_err']}")
    print("  oracle K for err <= " + ", ".join(f"{th}: {r[f'oracleK_err{th}']}" for th in ERR_OK))
    if name.startswith("nn_"):
        print(f"  same-task hit {r['same_task_rate']}  sim quartiles {r['sim_quartiles']}\n"
              f"  err k=1 by sim quartile {r['err_k1_by_sim_quartile']}  k=2 {r['err_k2_by_sim_quartile']}")
json.dump(out, open(os.path.join(SH, "summary.json"), "w"), indent=1)
