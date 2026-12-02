"""Measured-pool oracle: per trajectory, the best of ~30 candidate schedules (15 best by mean cost + 15 best by
its own cost), all evaluated for real. Bound on dynamic precision over that pool.

Upper bound on dynamic (per-input) step precision vs a static schedule, offline (rbcq1.75 per-channel).

Metric (per trajectory): e = mean_d |a_d - abar_d| / s_A^d over the first 10 actions x 7 dims, abar = bf16 action;
actions are already normalized per dimension by the dataset statistics, so s_A^d = 1 in this space.
Per trajectory (observation x noise seed): single-step costs c(k, b) (step k at b bits, other steps bf16).
static: one schedule minimizing the mean cost over all trajectories; oracle: each trajectory gets the schedule
minimizing its own cost (knows abar, so it bounds any runtime-adaptive policy at the same average bits).
Both are then evaluated for real per trajectory. Steps take widths in {2, 3, 4}; budget = average bits over steps.
Usage: dyn_oracle.py <worker> <n_workers>   (evaluation observations, tasks 0-2 of the 4 suites, 4 seeds)
"""

import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from rbcq import rbcq  # noqa: E402

WID, NW = int(sys.argv[1]), int(sys.argv[2])
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
lin = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
bank = {"bf16": [m.weight.data.clone() for m in lin]}
with torch.no_grad():
    rec = [rbcq(m.weight.data.float(), 1.75, 0) for m in lin]
    for b in (2, 3, 4):
        bank[b] = [r[b].to(m.weight.dtype) for r, m in zip(rec, lin)]
del rec
cur = {"k": None}


def setw(k):
    if cur["k"] != k:
        with torch.no_grad():
            for m, w in zip(lin, bank[k]):
                m.weight.data.copy_(w)
        cur["k"] = k


DT = -1.0 / STEPS
SEEDS, H, D = 4, 10, 7
trajs = []
for oi, (name, raw) in enumerate(observations):
    if oi % NW != WID:
        continue
    with torch.inference_mode():
        pad, pkv = prefix(pre(env_pre(dict(raw))))
    for s in range(SEEDS):
        trajs.append((f"{name}#s{s}", pad, pkv, torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s))))


@torch.no_grad()
def final(pad, pkv, noise, sched):
    x = noise.clone()
    with torch.inference_mode():
        for s in range(STEPS):
            setw(sched[s])
            v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
            x = x + DT * v
    return x[0, :H, :D]


out = {}
_saved = Path(f"eval_logs/quant8/oracle_costs_w{WID}.json")
if _saved.exists():
    out = {k: {"cost": {int(b): v for b, v in d["cost"].items()}} for k, d in json.load(open(_saved)).items()}
for tname, pad, pkv, noise in ([] if out else trajs):
    ref = final(pad, pkv, noise, ["bf16"] * STEPS)
    cost = {}
    for b in (2, 3, 4):
        row = []
        for k in range(STEPS):
            sch = ["bf16"] * STEPS
            sch[k] = b
            row.append((final(pad, pkv, noise, sch) - ref).abs().mean().item())
        cost[b] = row
    out[tname] = {"cost": cost}
    print(f"[w{WID}] costs {tname}", flush=True)
if not _saved.exists():
    json.dump(out, open(_saved, "w"), indent=1)

# wait for all workers' costs so the static schedule uses every trajectory
import time  # noqa: E402

while not all(Path(f"eval_logs/quant8/oracle_costs_w{w}.json").exists() for w in range(NW)):
    time.sleep(5)
allc = {}
for w in range(NW):
    allc.update(json.load(open(f"eval_logs/quant8/oracle_costs_w{w}.json")))
COMBOS = list(itertools.product((2, 3, 4), repeat=STEPS))


def best(costs, budget):
    bestv = None
    for c in COMBOS:
        if sum(c) > round(budget * STEPS):
            continue
        v = sum(costs[str(b) if str(b) in costs else b][k] for k, b in enumerate(c))
        if bestv is None or v < bestv[0]:
            bestv = (v, c)
    return list(bestv[1])


mean_cost = {str(b): [sum(t["cost"][str(b)][k] for t in allc.values()) / len(allc) for k in range(STEPS)] for b in (2, 3, 4)}


def ranked(costs, budget, n):
    vals = []
    for c in COMBOS:
        if sum(c) != round(budget * STEPS):
            continue
        vals.append((sum(costs[str(b)][k] for k, b in enumerate(c)), c))
    vals.sort()
    return [list(c) for _, c in vals[:n]]


res = {"budgets": {}}
for budget in (2.2, 2.3, 2.6):
    pool_mean = ranked(mean_cost, budget, 15)
    static = pool_mean[0]
    rows = []
    for tname, pad, pkv, noise in trajs:
        ref = final(pad, pkv, noise, ["bf16"] * STEPS)
        own = ranked({str(b): out[tname]["cost"][b] for b in (2, 3, 4)}, budget, 15)
        pool = {tuple(c) for c in pool_mean + own}
        errs = {c: (final(pad, pkv, noise, list(c)) - ref).abs().mean().item() for c in pool}
        best_c = min(errs, key=errs.get)
        rows.append({"traj": tname, "static": errs[tuple(static)], "oracle_pool": errs[best_c], "oracle_sched": "".join(map(str, best_c)), "pool": len(pool)})
    res["budgets"][str(budget)] = {"static_sched": "".join(map(str, static)), "rows": rows}
    ms = sum(r["static"] for r in rows) / len(rows)
    mo = sum(r["oracle_pool"] for r in rows) / len(rows)
    print(f"[w{WID}] budget {budget}: static {''.join(map(str, static))} err={ms:.4f}  oracle(pool, measured) err={mo:.4f}  gain={(1 - mo / ms) * 100:.1f}%", flush=True)
json.dump(res, open(f"eval_logs/quant8/oracle_pool_w{WID}.json", "w"), indent=1)
print("saved", flush=True)
