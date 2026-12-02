"""Layer x step cell costs for nested precision allocation (measurement step).

Cells: module group (q, kv, o, gate, up, down) x depth block (6 blocks of 3 layers) x step stage (0-5, 6-7, 8-9).
For each cell and width b in {3, 2}: that cell at b bits, everything else at 4 bits. Records the action error and the
final deviation vectors relative to the all-4-bit run (for additivity checks), plus the BitOPs saved.
Measured on calibration observations (tasks 3-5 of each suite), disjoint from the 12 evaluation observations.
Usage: layer_cells.py <fmt> <worker> <n_workers>
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from rbcq import rbcq  # noqa: E402

FMT, WORKER, NW = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [3, 4, 5]"))

R_, G_ = {"rbcq175c": (1.75, 0), "r2c": (2.0, 0)}[FMT]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MOD_GROUP = {"q_proj": "q", "k_proj": "kv", "v_proj": "kv", "o_proj": "o", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
GROUPS = ["q", "kv", "o", "gate", "up", "down"]
STAGES = {"s0-5": range(0, 6), "s6-7": range(6, 8), "s8-9": range(8, 10)}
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


def apply(bits_per_linear):
    with torch.no_grad():
        for i, b in enumerate(bits_per_linear):
            if cur[i] != b:
                named[i][2].weight.data.copy_(bank[b][i])
                cur[i] = b


def cell_members(group, block):
    return [i for i, (L, g, _) in enumerate(named) if g == group and L // 3 == block]


DT = -1.0 / STEPS
SEEDS, H, D = 4, 10, 7
prep = []
for _, raw in observations:
    with torch.inference_mode():
        pad, pkv = prefix(pre(env_pre(dict(raw))))
    noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]
    prep.append((pad, pkv, noises))


@torch.no_grad()
def traj(pad, pkv, noise, plan):
    """plan: list over steps of per-linear bit lists."""
    x = noise.clone()
    for s in range(STEPS):
        apply(plan[s])
        v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
        x = x + DT * v
    return x


def finals(plan):
    with torch.inference_mode():
        return torch.stack([traj(pad, pkv, n, plan)[0, :H, :D] for pad, pkv, noises in prep for n in noises])


ALL4 = [[4] * len(named) for _ in range(STEPS)]
ref = finals([["bf16"] * len(named) for _ in range(STEPS)])
f4 = finals(ALL4)
base_err = (f4 - ref).abs().mean().item()
cells = [(g, blk, st) for g in GROUPS for blk in range(6) for st in STAGES]
mine = [c for i, c in enumerate(cells) if i % NW == WORKER]
out = {"fmt": FMT, "all4_err": base_err, "cells": {}}
devs = {"ref": ref.cpu(), "all4": f4.cpu()}
print(f"[{FMT} w{WORKER}] all-4bit err={base_err:.4f}, {len(mine)} cells", flush=True)
for g, blk, st in mine:
    mem = cell_members(g, blk)
    for b in (3, 2):
        plan = [list(row) for row in ALL4]
        for s in STAGES[st]:
            for i in mem:
                plan[s][i] = b
        fb = finals(plan)
        e = (fb - ref).abs().mean().item()
        saved = sum(numel[i] for i in mem) * len(STAGES[st]) * (4 - b) / TOTAL  # drop in effective bits (param x step weighted)
        key = f"{g}|L{blk * 3}-{blk * 3 + 2}|{st}|{b}"
        out["cells"][key] = {"err": e, "d_err": e - base_err, "eff_bits_saved": saved}
        devs[key] = (fb - f4).cpu()
        print(f"[{FMT} w{WORKER}] {key:24s} err={e:.4f} d_err={e - base_err:+.5f} eff_bits_saved={saved:.4f}", flush=True)
    json.dump(out, open(f"eval_logs/quant6/cells_{FMT}_w{WORKER}.json", "w"), indent=1)
    torch.save(devs, f"eval_logs/quant6/cells_{FMT}_w{WORKER}_dev.pt")
print("saved", flush=True)
