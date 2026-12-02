"""Why does uniform asymmetric beat BCQ in action error despite higher weight MSE? (q=3, g=128)

Per expert linear: weight MSE, error on the largest-|w| weights, clipping of the group max, and the
layer OUTPUT error ||X W^T - X Wq^T|| with real activations X captured during denoising.
"""

import sys
from pathlib import Path

import torch

sys.argv += [] if len(sys.argv) > 1 else ["./vla_models/pi05_libero_finetuned"]
src = open(Path(__file__).with_name("quant_bcq_offline.py")).read()
exec(src.split("SEEDS, H, D = 4, 10, 7")[0]
     .replace('SUITES = "libero_spatial,libero_object,libero_goal,libero_10"', 'SUITES = "libero_10"')
     .replace('"task_ids = [0, 1, 2]"', '"task_ids = [0]"'))

names = [n for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
acts = {i: [] for i in range(len(linears))}
hooks = [m.register_forward_pre_hook(lambda mod, inp, i=i: acts[i].append(inp[0].detach().reshape(-1, inp[0].shape[-1])))
         for i, m in enumerate(linears)]
name, raw = observations[0]
batch = pre(env_pre(dict(raw)))
with torch.inference_mode():
    pad, pkv = prefix(batch)
    run(pad, pkv, torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(0)), "full")
for h in hooks:
    h.remove()
X = [torch.cat(a).float() for a in acts.values()]  # [10 steps * 50 tokens, in]

Q, G = 3, 128
agg = {k: dict(wmse=0.0, out=0.0, outref=0.0, tail=0.0, clip=0.0, n=0, ntail=0) for k in ("rtn_asym", "bcq_alt", "bcq_alt_z")}
per_kind = {}
with torch.no_grad():
    for i, (w, x) in enumerate(zip(orig, X)):
        w = w.float()
        y = x @ w.T
        thr = w.abs().flatten().kthvalue(int(0.99 * w.numel())).values  # top-1% magnitude
        big = w.abs() >= thr
        gmax = w.abs().reshape(-1, G).amax(-1)
        for k in agg:
            wq = quantize(w, k, Q, G).float()
            a = agg[k]
            a["wmse"] += ((wq - w) ** 2).sum().item()
            a["n"] += w.numel()
            a["tail"] += ((wq - w)[big] ** 2).sum().item()
            a["ntail"] += big.sum().item()
            a["clip"] += (1 - wq.abs().reshape(-1, G).amax(-1) / gmax).clamp_min(0).mean().item() / len(orig)
            e = ((x @ wq.T - y) ** 2).sum().item()
            a["out"] += e
            a["outref"] += (y**2).sum().item()
            kind = names[i].split(".")[-1]
            per_kind.setdefault((k, kind), [0.0, 0.0])
            per_kind[(k, kind)][0] += e
            per_kind[(k, kind)][1] += (y**2).sum().item()

print(f"\nq={Q}, g={G}; activations from {X[0].shape[0]} token-steps of a real libero_10 observation")
print(f"{'method':10s} {'weight MSE':>11s} {'top-1% |w| MSE':>15s} {'group max shrink':>17s} {'rel. output err':>16s}")
for k, a in agg.items():
    print(f"{k:10s} {a['wmse'] / a['n'] * 1e6:11.2f} {a['tail'] / a['ntail'] * 1e6:15.2f} {100 * a['clip']:16.1f}% {100 * (a['out'] / a['outref']) ** 0.5:15.2f}%")
print("\nrelative output error by layer type:")
for kind in TARGETS:
    print(f"  {kind:10s} " + "  ".join(f"{k}={100 * (per_kind[(k, kind)][0] / per_kind[(k, kind)][1]) ** 0.5:.2f}%" for k in agg))
