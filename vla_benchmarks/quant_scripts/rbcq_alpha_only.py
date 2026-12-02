"""Shared r=2 (int4) bit planes; the 2-bit mode reads planes 1-2 with a different alpha ratio (alpha table per precision).

See rbcq.py for the format. Offline action error, same 12 observations x 4 seeds.
"""


import json
import sys
from pathlib import Path

import torch

N_PLANES = 4


def _alphas(R, r, like):
    ratios = torch.tensor([r ** (N_PLANES - 1 - i) for i in range(N_PLANES)], device=like.device, dtype=like.dtype)
    return R * (15 / 16) * ratios / ratios.sum()  # [G, 4]


def rbcq(w, r, g, r_alpha=None):
    """Returns {width: reconstruction} for widths 4, 3, 2.

    Bits come from the r grid; r_alpha (default r) sets the alphas used to reconstruct, so the stored planes can be
    shared (r=2, int4) while a given precision mode reads them with a different alpha ratio.
    """
    shp = w.shape
    wg = w.reshape(-1, g or shp[1])
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    c, R = (lo + hi) / 2, (hi - lo) / 2
    alphas = _alphas(R, r, w)
    alphas_rec = alphas if r_alpha is None else _alphas(R, r_alpha, w)
    res, recon, out = wg - c, c.expand_as(wg).clone(), {}
    for i in range(N_PLANES):
        b = torch.where(res >= 0, 1.0, -1.0)
        recon = recon + alphas_rec[:, i : i + 1] * b
        res = res - alphas[:, i : i + 1] * b
        if i + 1 in (2, 3, 4):
            out[i + 1] = recon.reshape(shp)
    return out


from rbcq import rbcq  # noqa: F811

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    from shift_offline import shift_q

    w0 = torch.randn(64, 1024)
    for g in (256, 0):
        for m, rr in rbcq(w0, 2.0, g).items():
            d = (rr - shift_q(w0, 4, m, "mid", g)).abs().max().item()
            assert d < 1e-5, (g, m, d)
    print("sanity: r=2 == int4 shift (mid) for g256/channel, widths 4/3/2", flush=True)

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

    results = []
    for g in (0, 256):
        for ra in (1.5, 1.625, 1.75, 1.875, 2.0):
            with torch.no_grad():
                for lin, w in zip(linears, orig):
                    lin.weight.data.copy_(rbcq(w.float(), 2.0, g, r_alpha=ra)[2].to(lin.weight.dtype))
            e = evaluate()
            results.append(dict(g=g, bits_r=2.0, r_alpha=ra, bits=2, err=e))
            print(f"{'channel' if g == 0 else f'g{g}':8s} planes r=2, 2bit read with alpha ratio {ra:<5}  action_err={e:.4f}", flush=True)
            json.dump(results, open("eval_logs/quant4/rbcq_alpha_only.json", "w"), indent=1)
    with torch.no_grad():
        for lin, w in zip(linears, orig):
            lin.weight.data.copy_(w)
    print("saved eval_logs/quant4/rbcq_alpha_only.json", flush=True)
