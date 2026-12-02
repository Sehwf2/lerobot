"""Diagnose why BCQ trails int4 shift. Offline action error of nested ("store once, run at 4/3/2 bits") schemes on the pi0.5 action expert.

Error = mean |a - a_bf16| over the first 10 actions x 7 dims (normalized units), 12 LIBERO observations x 4 seeds
(same protocol as quant_bcq_g256.py). Schemes from nested_bcq.py: shift (TASQ int4), greedy, alt4, prog, direct.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from nested_bcq import WIDTHS, nested  # noqa: E402

sys.argv += [] if len(sys.argv) > 1 else ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
linears = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
           if n.split(".")[-1] in TARGETS]
orig = [m.weight.data.clone() for m in linears]
SEEDS, H, D = 4, 10, 7

prep = []
for name, raw in observations:
    batch = pre(env_pre(dict(raw)))
    with torch.inference_mode():
        pad, pkv = prefix(batch)
    noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]
    prep.append((pad, pkv, noises))


def evaluate():
    with torch.inference_mode():
        errs = [(run(pad, pkv, n, "full")[0, :H, :D] - r[0, :H, :D]).abs().mean().item()
                for (pad, pkv, noises), rr in zip(prep, refs) for n, r in zip(noises, rr)]
    return sum(errs) / len(errs)


with torch.inference_mode():
    refs = [[run(pad, pkv, n, "full") for n in noises] for pad, pkv, noises in prep]
nat = [(rr[i][0, :H, :D] - rr[j][0, :H, :D]).abs().mean().item() for rr in refs for i in range(SEEDS) for j in range(i + 1, SEEDS)]
print(f"natural seed-to-seed variation: {sum(nat) / len(nat):.4f}", flush=True)



def gain_fix(w, r, g=256):  # rescale each group so <w, r'> = <w, w> (undo MSE shrinkage)
    wg, rg = w.reshape(-1, g), r.reshape(-1, g)
    c = (wg * wg).sum(-1, keepdim=True) / (wg * rg).sum(-1, keepdim=True).clamp_min(1e-12)
    return (rg * c).reshape(w.shape)


def keep_top(w, r, frac=0.01):  # big weights left exact (diagnostic only)
    thr = w.abs().flatten().kthvalue(int(w.numel() * (1 - frac))).values
    return torch.where(w.abs() >= thr, w, r)


VARIANTS = {
    "prog": lambda w: nested(w, "prog", 256),
    "prog+gainfix": lambda w: {m: gain_fix(w, r) for m, r in nested(w, "prog", 256).items()},
    "prog+top1%exact": lambda w: {m: keep_top(w, r) for m, r in nested(w, "prog", 256).items()},
    "shift+top1%exact": lambda w: {m: keep_top(w, r) for m, r in nested(w, "shift", 256).items()},
}
results = []
for g in (256,):
    for method, fn in VARIANTS.items():
        with torch.no_grad():
            recon = [fn(w.float()) for w in orig]
        for m in WIDTHS:
            with torch.no_grad():
                for lin, r in zip(linears, recon):
                    lin.weight.data.copy_(r[m].to(lin.weight.dtype))
            e = evaluate()
            results.append(dict(method=method, g=g, bits=m, err=e))
            print(f"{'channel' if g == 0 else f'g{g}':8s} {method:7s} {m}bit  action_err={e:.4f}", flush=True)
        del recon
with torch.no_grad():
    for lin, w in zip(linears, orig):
        lin.weight.data.copy_(w)
json.dump(results, open("eval_logs/quant4/bcq_diagnose.json", "w"), indent=1)
