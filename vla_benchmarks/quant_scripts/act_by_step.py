"""Per-denoising-step input activation magnitude of pi0.5 expert linears, focused on outlier-weight columns.

For every expert linear and step s (0..9) records mean |x_c| over action tokens, per input channel c.
Reports, for input channels that hold many top-1% |w| weights, how large their activation is per step relative to
the median channel of the same layer input, and the share of the layer output carried by top-1% weights per step.
12 LIBERO observations x 2 noise seeds, bf16 weights.
"""

import collections
import json
import sys
from pathlib import Path

import torch

sys.argv += [] if len(sys.argv) > 1 else ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
named = [(int(n.split(".")[0]), n.split(".")[-1], m)
         for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
allw = torch.cat([m.weight.detach().float().abs().flatten() for _, _, m in named])
THR = allw.kthvalue(int(allw.numel() * 0.99)).values.item()
del allw

state = {"step": None}
acc = collections.defaultdict(lambda: torch.zeros(STEPS, 1, device=dev))  # (L, mod) -> [STEPS, in]
cnt = collections.Counter()
big_share = collections.defaultdict(lambda: torch.zeros(STEPS, device=dev))  # |W_big x| / |W x| per step


def hook(key, mod):
    def fn(_, inp):
        s = state["step"]
        if s is None:
            return
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
        a = x.abs().mean(0)
        if acc[key].shape[1] != a.numel():
            acc[key] = torch.zeros(STEPS, a.numel(), device=dev)
        acc[key][s] += a
        w = mod.weight.detach().float()
        y_all = x @ w.T
        y_big = x @ torch.where(w.abs() >= THR, w, 0.0).T
        big_share[key][s] += (y_big.norm() / y_all.norm().clamp_min(1e-12))
        cnt[(key, s)] += 1
    return fn


for L, name, m in named:
    m.register_forward_pre_hook(hook((L, name), m))

orig_step = expert_step


def counted_step(*a, **k):
    out = orig_step(*a, **k)
    state["step"] += 1
    return out


SEEDS = 2
for obs_name, raw in observations:
    batch = pre(env_pre(dict(raw)))
    with torch.inference_mode():
        pad, pkv = prefix(batch)
        for sd in range(SEEDS):
            noise = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(sd))
            state["step"] = 0
            globals()["expert_step"] = counted_step
            run(pad, pkv, noise, "full")
            globals()["expert_step"] = orig_step
            state["step"] = None

by_key = {(LL, nn): mm for LL, nn, mm in named}
out = {"thr": THR, "layers": {}}
for (L, name), a in acc.items():
    n = torch.tensor([cnt[((L, name), s)] for s in range(STEPS)], device=dev)[:, None].clamp_min(1)
    a = a / n
    w = by_key[(L, name)].weight.detach().float()
    bigcol = (w.abs() >= THR).sum(0)
    cols = bigcol.argsort(descending=True)[:5].tolist()
    med = a.median(-1).values
    out["layers"][f"L{L}.{name}"] = {
        "median_act_by_step": med.tolist(),
        "big_share_by_step": (big_share[(L, name)] / n[:, 0]).tolist(),
        "top_cols": [{"col": c, "n_big": int(bigcol[c]), "act_by_step": a[:, c].tolist(),
                      "ratio_to_median_by_step": (a[:, c] / med.clamp_min(1e-12)).tolist()} for c in cols],
    }
json.dump(out, open("eval_logs/quant4/act_by_step.json", "w"), indent=1)
print("saved eval_logs/quant4/act_by_step.json", flush=True)
