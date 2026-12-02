"""Re-run of the layer x step allocation with steps 8-9 kept at 4 bits for every layer (offline).

A: previous joint DP allocation with every s8-9 cell raised to 4 bits (budget grows; reported).
B: s8-9 fixed at 4 bits, DP re-optimizes the s0-5 / s6-7 cells under the same effective-bit budget.
Compared with the step-only allocation at the same budget. Same data split and metric as alloc_eval.py.

Original header follows.

Layer x step precision allocation at matched effective bits (BitOPs), offline comparison.

Cell costs come from layer_cells.py (calibration observations): cost(cell, b) = mean |final deviation| caused by
putting that cell at b bits with everything else at 4 bits. Allocations minimize the summed cost subject to an
effective-bit budget (param x step weighted), by exact DP over cells. Compared at each budget:
  joint     per (module group, depth block, step stage) cell          (layer x step)
  step      one width per step stage, shared by all layers             (step only)
  layer     one width per (module group, depth block), all steps       (layer only)
  random    random cell order lowered to 2 bits until the budget is met (control, 5 draws)
Evaluated on the 12 evaluation observations (tasks 0-2), disjoint from the calibration set; also checks additivity
(sum of cell deviation vectors vs actual) on the calibration observations.
Usage: alloc_eval.py <fmt>
"""

import itertools
import json
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from rbcq import rbcq  # noqa: E402

FMT = sys.argv[1]
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

R_, G_ = {"rbcq175c": (1.75, 0), "r2c": (2.0, 0)}[FMT]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MOD_GROUP = {"q_proj": "q", "k_proj": "kv", "v_proj": "kv", "o_proj": "o", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
GROUPS = ["q", "kv", "o", "gate", "up", "down"]
STAGES = {"s0-5": list(range(0, 6)), "s6-7": [6, 7], "s8-9": [8, 9]}
named = [(int(n.split(".")[0]), MOD_GROUP[n.split(".")[-1]], m)
         for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
numel = [m.weight.numel() for _, _, m in named]
TOTAL = sum(numel) * STEPS
bank = {"bf16": [m.weight.data.clone() for _, _, m in named]}
with torch.no_grad():
    rec = [rbcq(m.weight.data.float(), R_, G_) for _, _, m in named]
    for b in (2, 3, 4):
        bank[b] = [r[b].to(m.weight.dtype) for r, (_, _, m) in zip(rec, named)]
del rec
cur = [None] * len(named)


def apply(bits):
    with torch.no_grad():
        for i, b in enumerate(bits):
            if cur[i] != b:
                named[i][2].weight.data.copy_(bank[b][i])
                cur[i] = b


CELLS = [(g, blk, st) for g in GROUPS for blk in range(6) for st in STAGES]
members = {c: [i for i, (L, g, _) in enumerate(named) if g == c[0] and L // 3 == c[1]] for c in CELLS}
saved_unit = {c: sum(numel[i] for i in members[c]) * len(STAGES[c[2]]) / TOTAL for c in CELLS}  # eff bits per 1-bit drop


def key(c, b):
    return f"{c[0]}|L{c[1] * 3}-{c[1] * 3 + 2}|{c[2]}|{b}"


summ = {r["key"]: r for r in json.load(open(f"eval_logs/quant6/cells_{FMT}_summary.json"))}
cost = {(c, b): (summ[key(c, b)]["cost"] if b < 4 else 0.0) for c in CELLS for b in (2, 3, 4)}


def plan_of(alloc):
    plan = [[4] * len(named) for _ in range(STEPS)]
    for c, b in alloc.items():
        for s in STAGES[c[2]]:
            for i in members[c]:
                plan[s][i] = b
    return plan


def eff_bits(alloc):
    return 4 - sum(saved_unit[c] * (4 - b) for c, b in alloc.items())


def dp(units, budget_bits, fixed=None):
    """units: list of (cell list). Each unit picks one width for all its cells. Minimize cost, eff bits <= budget.
    fixed: {cell: width} kept as is and charged against the budget."""
    fixed = fixed or {}
    budget_bits = budget_bits + sum(saved_unit[c] * (4 - b) for c, b in fixed.items())
    RES = 2000
    need = round((4 - budget_bits) * RES)
    INF = float("inf")
    best = {0: (0.0, [])}
    for u in units:
        nxt = {}
        for got, (cst, ch) in best.items():
            for b in (4, 3, 2):
                g2 = min(need, got + round(sum(saved_unit[c] for c in u) * (4 - b) * RES))
                c2 = cst + sum(cost[(c, b)] for c in u)
                if c2 < nxt.get(g2, (INF,))[0]:
                    nxt[g2] = (c2, ch + [b])
        best = nxt
    c_, ch = best[need] if need in best else best[max(best)]  # budget unreachable -> lowest achievable bits
    alloc = {c: b for u, b in zip(units, ch) for c in u}
    alloc.update(fixed)
    return alloc


DT = -1.0 / STEPS
SEEDS, H, D = 4, 10, 7


def tid(n):
    return int(n.split("[")[1].rstrip("]"))


def prep_of(obs):
    out = []
    for _, raw in obs:
        with torch.inference_mode():
            pad, pkv = prefix(pre(env_pre(dict(raw))))
        out.append((pad, pkv, [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]))
    return out


EVAL = prep_of([o for o in observations if tid(o[0]) <= 2])


@torch.no_grad()
def finals(prep, plan):
    res = []
    with torch.inference_mode():
        for pad, pkv, noises in prep:
            for n in noises:
                x = n.clone()
                for s in range(STEPS):
                    apply(plan[s])
                    v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
                    x = x + DT * v
                res.append(x[0, :H, :D])
    return torch.stack(res)


BF = [["bf16"] * len(named) for _ in range(STEPS)]
ref_eval = finals(EVAL, BF)
out = {"fmt": FMT, "runs": []}

prev = {(r["budget"], r["method"]): r for r in json.load(open(f"eval_logs/quant6/alloc_{FMT}.json"))["runs"]}


def from_saved(a):
    out = {}
    for c in CELLS:
        k = key(c, 2)
        out[c] = a[k[: k.rfind("|")]]
    return out


units_joint = [[c] for c in CELLS]
units_step = [[c for c in CELLS if c[2] == st] for st in STAGES]
free = [[c] for c in CELLS if c[2] != "s8-9"]
fixed = {c: 4 for c in CELLS if c[2] == "s8-9"}
for budget in (2.4, 2.6):
    joint = from_saved(prev[(budget, "joint")]["alloc"])
    A = dict(joint)
    A.update(fixed)
    cands = {"joint_prev": joint, "A_s89_raised": A, "B_s89_fixed_reopt": dp(free, budget, fixed), "step": dp(units_step, budget)}
    for name, alloc in cands.items():
        e = (finals(EVAL, plan_of(alloc)) - ref_eval).abs().mean().item()
        eb = eff_bits(alloc)
        out["runs"].append({"budget": budget, "method": name, "eff_bits": eb, "err": e,
                            "alloc": {key(c, b)[: key(c, b).rfind("|")]: b for c, b in alloc.items()}})
        print(f"[{FMT}] budget {budget} {name:18s} eff_bits={eb:.3f} action_err={e:.4f}", flush=True)
        json.dump(out, open(f"eval_logs/quant6/alloc_fix_{FMT}.json", "w"), indent=1)
apply(["bf16"] * len(named))
print("saved", flush=True)
