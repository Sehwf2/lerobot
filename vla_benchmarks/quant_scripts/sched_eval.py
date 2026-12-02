"""Stage 2 of the step-schedule study: compare per-step bit schedules at matched average bits (offline action error).

Schedules are lists of 10 per-step widths (step 0 = noisiest). Includes late-high, early-high (reverse control),
random placements (control), uniform, and an "opt" schedule found by minimizing the additive per-step cost
c(k, b) (stage-1 single-step errors with all other steps bf16; c(k, 4) measured here) under a total-bit budget.
Usage: sched_eval.py <fmt> [n_random]   fmt in {rbcq175c, r2c, r2g256}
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
N_RANDOM = int(sys.argv[2]) if len(sys.argv) > 2 else 3
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

R_, G_ = {"rbcq175c": (1.75, 0), "r2c": (2.0, 0), "r2g256": (2.0, 256)}[FMT]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
named = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
bank = {"bf16": [m.weight.data.clone() for m in named]}
with torch.no_grad():
    rec = [rbcq(m.weight.data.float(), R_, G_) for m in named]
    for b in (2, 3, 4):
        bank[b] = [r[b].to(m.weight.dtype) for r, m in zip(rec, named)]
del rec
cur = {"k": None}


def set_weights(kind):
    if cur["k"] != kind:
        with torch.no_grad():
            for m, w in zip(named, bank[kind]):
                m.weight.data.copy_(w)
        cur["k"] = kind


DT = -1.0 / STEPS
SEEDS, H, D = 4, 10, 7
prep = []
for _, raw in observations:
    with torch.inference_mode():
        pad, pkv = prefix(pre(env_pre(dict(raw))))
    noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]
    prep.append((pad, pkv, noises))


@torch.no_grad()
def traj(pad, pkv, noise, sched):
    x = noise.clone()
    for s in range(STEPS):
        set_weights(sched[s])
        v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
        x = x + DT * v
    return x


with torch.inference_mode():
    refs = [[traj(pad, pkv, n, ["bf16"] * STEPS) for n in noises] for pad, pkv, noises in prep]


def evaluate(sched):
    with torch.inference_mode():
        errs = [(traj(pad, pkv, n, sched)[0, :H, :D] - r[0, :H, :D]).abs().mean().item()
                for (pad, pkv, noises), rr in zip(prep, refs) for n, r in zip(noises, rr)]
    return sum(errs) / len(errs)


# additive per-step costs: stage-1 values for 2/3 bits, measure 4 bits here
s1 = json.load(open(f"eval_logs/quant5/step_sens_{FMT}_main.json"))
cost = {2: s1["2bit"]["single_step_err"], 3: s1["3bit"]["single_step_err"], 4: []}
for k in range(STEPS):
    sch = ["bf16"] * STEPS
    sch[k] = 4
    cost[4].append(evaluate(sch))
print(f"[{FMT}] c(k,4): " + " ".join(f"{v:.4f}" for v in cost[4]), flush=True)


def opt_schedule(total_bits):
    best = None
    for combo in itertools.product((2, 3, 4), repeat=STEPS):
        if sum(combo) != total_bits:
            continue
        c = sum(cost[b][k] for k, b in enumerate(combo))
        if best is None or c < best[0]:
            best = (c, list(combo))
    return best[1]


def random_scheds(n_high, n, rng):
    out = []
    for _ in range(n):
        idx = set(rng.sample(range(STEPS), n_high))
        out.append([4 if k in idx else 2 for k in range(STEPS)])
    return out


rng = random.Random(0)
S = {
    "all2": [2] * 10, "all3": [3] * 10, "all4": [4] * 10,
    "late2.3": [2] * 8 + [3, 4],
    "late2.6": [2] * 7 + [4] * 3, "early2.6": [4] * 3 + [2] * 7,
    "late3.0": [2] * 5 + [4] * 5, "early3.0": [4] * 5 + [2] * 5,
    "stair3.0": [2] * 3 + [3] * 4 + [4] * 3,
    "opt2.3": opt_schedule(23), "opt2.6": opt_schedule(26), "opt3.0": opt_schedule(30),
}
for i, s in enumerate(random_scheds(3, N_RANDOM, rng)):
    S[f"random2.6_{i}"] = s
for i, s in enumerate(random_scheds(5, N_RANDOM, rng)):
    S[f"random3.0_{i}"] = s

results = {"fmt": FMT, "cost": cost, "schedules": {}}
for name, sch in S.items():
    e = evaluate(sch)
    results["schedules"][name] = {"sched": sch, "avg_bits": sum(sch) / 10, "err": e, "pred_additive": sum(cost[b][k] for k, b in enumerate(sch))}
    print(f"[{FMT}] {name:13s} avg={sum(sch) / 10:.1f} sched={''.join(map(str, sch))}  action_err={e:.4f}", flush=True)
    json.dump(results, open(f"eval_logs/quant5/sched_{FMT}{'_rand' if N_RANDOM > 3 else ''}.json", "w"), indent=1)
set_weights("bf16")
print("saved", flush=True)
