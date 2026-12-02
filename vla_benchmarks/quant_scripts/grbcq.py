"""Per-group adaptive r for range-anchored BCQ (no MSE): r chosen per group from its spread rho = sigma/R.

Rule (one global knob k): pick r per group so the 2-bit inner level (alpha1 - alpha2) equals k * sigma,
with sum(alpha) = 15R/16 fixed (outer level anchored to the range). r clamped to [1.25, 2.5].
k is compared by offline action error (same 12 observations x 4 seeds). Format/bits as in rbcq.py.
"""

import json
import sys
from pathlib import Path

import torch

N_PLANES = 4
R_GRID = torch.linspace(1.25, 2.5, 251)
_ratios = torch.stack([R_GRID ** (N_PLANES - 1 - i) for i in range(N_PLANES)], -1)
INNER = (15 / 16) * (_ratios[:, 0] - _ratios[:, 1]) / _ratios.sum(-1)  # 2-bit inner level / R, increasing in r


def grbcq(w, k, g):
    """Returns ({width: reconstruction}, per-group r)."""
    shp = w.shape
    wg = w.reshape(-1, g or shp[1])
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    c, R = (lo + hi) / 2, ((hi - lo) / 2).clamp_min(1e-12)
    target = (k * wg.std(-1, keepdim=True) / R).clamp(INNER[0].item(), INNER[-1].item())
    idx = torch.searchsorted(INNER.to(w.device), target.contiguous()).clamp(max=len(R_GRID) - 1)
    r = R_GRID.to(w.device)[idx]  # [G, 1]
    ratios = torch.cat([r ** (N_PLANES - 1 - i) for i in range(N_PLANES)], -1)
    alphas = R * (15 / 16) * ratios / ratios.sum(-1, keepdim=True)
    res, recon, out = wg - c, c.expand_as(wg).clone(), {}
    for i in range(N_PLANES):
        b = torch.where(res >= 0, 1.0, -1.0)
        recon = recon + alphas[:, i : i + 1] * b
        res = res - alphas[:, i : i + 1] * b
        if i + 1 in (2, 3, 4):
            out[i + 1] = recon.reshape(shp)
    return out, r


if __name__ == "__main__":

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
    for _, raw in observations:
        with torch.inference_mode():
            pad, pkv = prefix(pre(env_pre(dict(raw))))
        noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]
        prep.append((pad, pkv, noises))
    with torch.inference_mode():
        refs = [[run(pad, pkv, n, "full") for n in noises] for pad, pkv, noises in prep]

    def evaluate():
        with torch.inference_mode():
            errs = [(run(pad, pkv, n, "full")[0, :H, :D] - r_[0, :H, :D]).abs().mean().item()
                    for (pad, pkv, noises), rr in zip(prep, refs) for n, r_ in zip(noises, rr)]
        return sum(errs) / len(errs)

    norm = sum((w.float() ** 2).sum().item() for w in orig)
    results = []
    for g in (0, 256):
        for k in (0.4, 0.5, 0.6, 0.7, 0.8):
            with torch.no_grad():
                outs = [grbcq(w.float(), k, g) for w in orig]
                recon = [o[0] for o in outs]
                rs = torch.cat([o[1].flatten().cpu() for o in outs])
            rq = [round(v, 2) for v in torch.quantile(rs[::7], torch.tensor([0.1, 0.5, 0.9])).tolist()]
            for m in (4, 3, 2):
                with torch.no_grad():
                    for lin, rec in zip(linears, recon):
                        lin.weight.data.copy_(rec[m].to(lin.weight.dtype))
                mse = sum(((rec[m] - w.float()) ** 2).sum().item() for rec, w in zip(recon, orig)) / norm
                e = evaluate()
                results.append(dict(g=g, k=k, bits=m, err=e, rel_mse=mse, r_p10_p50_p90=rq))
                print(f"{'channel' if g == 0 else f'g{g}':8s} k={k:<4} r(p10/50/90)={rq} {m}bit  action_err={e:.4f}  rel_mse={mse:.3f}", flush=True)
            del recon, outs
            json.dump(results, open("eval_logs/quant4/grbcq.json", "w"), indent=1)
    with torch.no_grad():
        for lin, w in zip(linears, orig):
            lin.weight.data.copy_(w)
    print("saved eval_logs/quant4/grbcq.json", flush=True)
