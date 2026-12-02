"""Coordinator for the measured layer x step allocation search (CPU only; dispatches to search_worker.py).

exp1: start 2222223344 (eff 2.6 bits). Each round lowers one cell by 1 bit: candidates pre-ranked by the cell-cost
      proxy (layer_cells.py), top 9 + 3 random, each evaluated for real on the calibration set; accept the
      smallest (actual error increase) / (effective bits saved). Runs down to 2.2 effective bits, recording the curve.
      Random control: lower random cells (no search). Checkpoints at 2.5/2.4/2.3/2.2 are re-evaluated on the
      evaluation set together with the step-only optimum at the same bits.
exp2: start 2222222244 (eff 2.4). Each round tries budget-neutral swaps (raise A by 1, lower B by 1, bits not above
      2.4): top 12 by proxy evaluated for real; accept the best improvement; stop after 3 rounds without improvement.
Usage: search_coord.py <exp1|exp2> <n_workers>
"""

import itertools
import json
import random
import sys
import time
import uuid
from pathlib import Path

EXP, NW = sys.argv[1], int(sys.argv[2])
ROOT = Path("eval_logs/quant7")
GROUPS = ["q", "kv", "o", "gate", "up", "down"]
STAGES = ["0-5", "6", "7", "8", "9"]
N_STEPS = {"0-5": 6, "6": 1, "7": 1, "8": 1, "9": 1}
SHAPES = {"q": 2048 * 1024, "kv": 2 * 256 * 1024, "o": 1024 * 2048, "gate": 4096 * 1024, "up": 4096 * 1024, "down": 1024 * 4096}
TOTAL = sum(SHAPES.values()) * 18 * 10
CELLS = [(g, blk, st) for g in GROUPS for blk in range(6) for st in STAGES]
UNIT = {c: SHAPES[c[0]] * 3 * N_STEPS[c[2]] / TOTAL for c in CELLS}  # eff bits per 1-bit change


def ck(c):
    return f"{c[0]}|{c[1]}|{c[2]}"


def eff(alloc):
    return 4 - sum(UNIT[c] * (4 - b) for c, b in alloc.items())


# proxy: measured single-cell costs on 3 coarse stages (layer_cells.py), split over the steps of each fine stage
summ = {r["key"]: r["cost"] for r in json.load(open("eval_logs/quant6/cells_rbcq175c_summary.json"))}
COARSE = {"0-5": ("s0-5", 1.0), "6": ("s6-7", 0.5), "7": ("s6-7", 0.5), "8": ("s8-9", 0.5), "9": ("s8-9", 0.5)}


def proxy(c, b):
    if b == 4:
        return 0.0
    st, frac = COARSE[c[2]]
    return summ[f"{c[0]}|L{c[1] * 3}-{c[1] * 3 + 2}|{st}|{b}"] * frac


def evaluate_many(allocs, which):
    ids = []
    for i, a in enumerate(allocs):
        jid = f"{EXP}_{which}_{uuid.uuid4().hex[:8]}"
        d = ROOT / "jobs" / f"w{i % NW}"
        tmp = d / f".{jid}.tmp"
        tmp.write_text(json.dumps({"id": jid, "alloc": {ck(c): b for c, b in a.items()}, "set": which}))
        tmp.rename(d / f"{jid}.json")
        ids.append(jid)
    out = []
    for jid in ids:
        f = ROOT / "results" / f"{jid}.json"
        while not f.exists():
            time.sleep(0.5)
        out.append(json.loads(f.read_text())["err"])
    return out


def sched_alloc(per_stage):
    return {c: per_stage[c[2]] for c in CELLS}


# step-only optimum at a given effective-bit budget, from stage-1 per-step costs (additive within 4% for steps)
s1 = json.load(open("eval_logs/quant5/step_sens_rbcq175c_main.json"))
s2 = json.load(open("eval_logs/quant5/sched_rbcq175c.json"))
step_cost = {2: s1["2bit"]["single_step_err"], 3: s1["3bit"]["single_step_err"], 4: s2["cost"]["4"]}


def step_only(budget):
    best = None
    for tail in itertools.product((2, 3, 4), repeat=5):  # steps 0-5 share one width (stage "0-5")
        combo = (tail[0],) * 6 + tail[1:]
        if sum(combo) / 10 > budget + 1e-9:
            continue
        c = sum(step_cost[b][k] for k, b in enumerate(combo))
        if best is None or c < best[0]:
            best = (c, combo)
    combo = best[1]
    return combo, {c: (combo[0] if c[2] == "0-5" else combo[int(c[2])]) for c in CELLS}


log = {"exp": EXP, "rounds": []}
logf = ROOT / f"{EXP}.json"
rng = random.Random(0)

if EXP == "exp1":
    alloc = sched_alloc({"0-5": 2, "6": 3, "7": 3, "8": 4, "9": 4})
    base = evaluate_many([alloc], "cal")[0]
    log["start"] = {"eff": eff(alloc), "err_cal": base}
    print(f"start eff={eff(alloc):.3f} err_cal={base:.4f}", flush=True)
    checkpoints, snaps = [2.5, 2.4, 2.3, 2.2], {}
    while eff(alloc) > 2.2 + 1e-9:
        cand = [c for c in CELLS if alloc[c] > 2]
        if not cand:
            break
        ranked = sorted(cand, key=lambda c: (proxy(c, alloc[c] - 1) - proxy(c, alloc[c])) / UNIT[c])
        pick = ranked[:9] + rng.sample(ranked[9:], min(3, max(0, len(ranked) - 9)))
        trials = []
        for c in pick:
            a = dict(alloc)
            a[c] -= 1
            trials.append(a)
        errs = evaluate_many(trials, "cal")
        scores = [(e - base) / UNIT[c] for e, c in zip(errs, pick)]
        j = min(range(len(pick)), key=lambda i: scores[i])
        alloc, base = trials[j], errs[j]
        log["rounds"].append({"cell": ck(pick[j]), "to_bits": alloc[pick[j]], "eff": eff(alloc), "err_cal": base,
                              "n_tried": len(pick), "from_proxy_top9": j < 9})
        print(f"round {len(log['rounds']):3d}: lower {ck(pick[j]):14s} -> {alloc[pick[j]]}  eff={eff(alloc):.3f}  err_cal={base:.4f}", flush=True)
        for cp in checkpoints:
            if cp not in snaps and eff(alloc) <= cp + 1e-9:
                snaps[cp] = dict(alloc)
        logf.write_text(json.dumps(log, indent=1))
    # random-cell control with the same start and the same checkpoints
    ralloc, rsnaps = sched_alloc({"0-5": 2, "6": 3, "7": 3, "8": 4, "9": 4}), {}
    while eff(ralloc) > 2.2 + 1e-9:
        cand = [c for c in CELLS if ralloc[c] > 2]
        c = rng.choice(cand)
        ralloc[c] -= 1
        for cp in checkpoints:
            if cp not in rsnaps and eff(ralloc) <= cp + 1e-9:
                rsnaps[cp] = dict(ralloc)
    log["final"] = []
    for cp in checkpoints:
        combo, salloc = step_only(cp)
        rows = [("searched", snaps.get(cp)), ("random", rsnaps.get(cp)), ("step_only", salloc)]
        rows = [(n, a) for n, a in rows if a is not None]
        errs = evaluate_many([a for _, a in rows], "eval")
        for (n, a), e in zip(rows, errs):
            log["final"].append({"checkpoint": cp, "method": n, "eff": eff(a), "err_eval": e,
                                 "step_sched": "".join(map(str, combo)) if n == "step_only" else None,
                                 "alloc": {ck(c): b for c, b in a.items()}})
            print(f"[eval] {cp} {n:10s} eff={eff(a):.3f} err_eval={e:.4f}", flush=True)
        logf.write_text(json.dumps(log, indent=1))
else:
    budget = 2.4
    alloc = sched_alloc({"0-5": 2, "6": 2, "7": 2, "8": 4, "9": 4})
    base = evaluate_many([alloc], "cal")[0]
    log["start"] = {"eff": eff(alloc), "err_cal": base}
    print(f"start eff={eff(alloc):.3f} err_cal={base:.4f}", flush=True)
    stale = 0
    while stale < 3 and len(log["rounds"]) < 25:
        pairs = []
        for a_ in CELLS:
            if alloc[a_] == 4:
                continue
            for b_ in CELLS:
                if b_ == a_ or alloc[b_] == 2:
                    continue
                if eff(alloc) + UNIT[a_] - UNIT[b_] > budget + 1e-9:
                    continue
                gain = proxy(a_, alloc[a_]) - proxy(a_, alloc[a_] + 1)
                loss = proxy(b_, alloc[b_] - 1) - proxy(b_, alloc[b_])
                pairs.append((loss - gain, a_, b_))
        pairs.sort()
        pick = pairs[:12]
        trials = []
        for _, a_, b_ in pick:
            t = dict(alloc)
            t[a_] += 1
            t[b_] -= 1
            trials.append(t)
        errs = evaluate_many(trials, "cal") if trials else []
        if errs and min(errs) < base:
            j = min(range(len(errs)), key=lambda i: errs[i])
            alloc, base = trials[j], errs[j]
            stale = 0
            log["rounds"].append({"raise": ck(pick[j][1]), "lower": ck(pick[j][2]), "eff": eff(alloc), "err_cal": base})
            print(f"round {len(log['rounds']):3d}: raise {ck(pick[j][1])} lower {ck(pick[j][2])}  eff={eff(alloc):.3f}  err_cal={base:.4f}", flush=True)
        else:
            stale += 1
            print(f"no improvement among {len(errs)} swaps (stale {stale})", flush=True)
        logf.write_text(json.dumps(log, indent=1))
    start = sched_alloc({"0-5": 2, "6": 2, "7": 2, "8": 4, "9": 4})
    errs = evaluate_many([start, alloc], "eval")
    log["final"] = [{"method": "step_only_2222222244", "eff": eff(start), "err_eval": errs[0]},
                    {"method": "swapped", "eff": eff(alloc), "err_eval": errs[1], "alloc": {ck(c): b for c, b in alloc.items()}}]
    for r in log["final"]:
        print(f"[eval] {r['method']:22s} eff={r['eff']:.3f} err_eval={r['err_eval']:.4f}", flush=True)
    logf.write_text(json.dumps(log, indent=1))
print("done", flush=True)
