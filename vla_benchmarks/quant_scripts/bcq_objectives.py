"""Non-MSE ways to pick per-group BCQ scale factors (non-uniform), nested 4/3/2-bit, per output channel.

Format as in rbcq.py: w_hat = c + sum_i alpha_i b_i, c = mid-range, bits by successive sign of the residual, the
m-bit code is the first m planes. Per group (row) the 4 alphas are chosen from a shared candidate set:
neighbour ratios (alpha_1/alpha_2, alpha_2/alpha_3, alpha_3/alpha_4) in {1.5, 1.75, 2, 2.5}^3 and outer level
sum(alpha) in {0.4 ... 1.0} x R. Objective = 0.5 L(2-bit) + 0.3 L(3-bit) + 0.2 L(4-bit) with
  mse        sum (w - w_hat)^2                         (free; reference: should clip large weights)
  A_range    sum (w - w_hat)^2, outer level fixed at 15/16 R
  B_p4/p8    sum |w - w_hat|^p
  C_g1/g2    sum |w|^gamma (w - w_hat)^2
plus fixed references r2 (uniform) and r175. Offline action error on the 12 evaluation observations x 4 seeds,
for uniform widths 4/3/2 and the step schedule 2222222224 (2.2 effective bits).
Usage: bcq_objectives.py <comma-separated methods>
"""

import itertools
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from rbcq import rbcq  # noqa: E402

RATIOS = (1.5, 1.75, 2.0, 2.5)
OUTER = (0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.9375, 1.0)
LAMBDA = {2: 0.5, 3: 0.3, 4: 0.2}


def shapes():
    out = []
    for r1, r2, r3 in itertools.product(RATIOS, repeat=3):
        a = torch.tensor([r1 * r2 * r3, r2 * r3, r3, 1.0])
        out.append(a / a.sum())
    return out


SHAPES = shapes()


def codes(u, alphas):
    """u: [G, n] centered weights / R; alphas: [4] (units of R). Returns {m: recon/R}."""
    res, rec, out = u, torch.zeros_like(u), {}
    for i in range(4):
        b = torch.where(res >= 0, 1.0, -1.0)
        rec = rec + alphas[i] * b
        res = res - alphas[i] * b
        if i >= 1:
            out[i + 1] = rec
    return out


def loss(u, rec, method, wabs):
    e = u - rec
    if method in ("mse", "A_range"):
        return (e * e).sum(-1)
    if method.startswith("B_p"):
        return e.abs().pow(int(method[3:])).sum(-1)
    if method.startswith("C_g"):
        return (wabs.pow(int(method[3:])) * e * e).sum(-1)
    raise ValueError(method)


@torch.no_grad()
def fit(w, method, return_params=False):
    """Per-row alpha choice; returns {m: reconstruction} for m in 2, 3, 4 (and (c, alphas) if return_params)."""
    if method == "r2":
        return rbcq(w, 2.0, 0)
    if method == "r175":
        return rbcq(w, 1.75, 0)
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    c, R = (lo + hi) / 2, ((hi - lo) / 2).clamp_min(1e-12)
    u = (w - c) / R
    wabs = w.abs() / w.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    outers = (15 / 16,) if method == "A_range" else OUTER
    best_l = torch.full((w.shape[0],), float("inf"), device=w.device)
    best_a = torch.zeros(w.shape[0], 4, device=w.device)
    for o in outers:
        for s in SHAPES:
            a = (s * o).to(w.device)
            rec = codes(u, a)
            l_ = sum(LAMBDA[m] * loss(u, rec[m], method, wabs) for m in (2, 3, 4))
            upd = l_ < best_l
            best_l = torch.where(upd, l_, best_l)
            best_a[upd] = a
    res, rec, out = u, torch.zeros_like(u), {}
    for i in range(4):
        b = torch.where(res >= 0, 1.0, -1.0)
        rec = rec + best_a[:, i : i + 1] * b
        res = res - best_a[:, i : i + 1] * b
        if i >= 1:
            out[i + 1] = rec * R + c
    return (out, c, best_a * R) if return_params else out


if __name__ == "__main__":
    METHODS = sys.argv[1].split(",")
    sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
    SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
    exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
         .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
         .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))
    TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    lin = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
    orig = [m.weight.data.clone() for m in lin]
    DT = -1.0 / STEPS
    SEEDS, H, D = 4, 10, 7
    prep = []
    for _, raw in observations:
        with torch.inference_mode():
            pad, pkv = prefix(pre(env_pre(dict(raw))))
        prep.append((pad, pkv, [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]))
    cur = {"k": None}

    def setw(bank, k):
        if cur["k"] != k:
            with torch.no_grad():
                for m, w in zip(lin, bank[k]):
                    m.weight.data.copy_(w)
            cur["k"] = k

    def finals(bank, sched):
        res = []
        with torch.inference_mode():
            for pad, pkv, noises in prep:
                for n in noises:
                    x = n.clone()
                    for s in range(STEPS):
                        setw(bank, sched[s])
                        v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
                        x = x + DT * v
                    res.append(x[0, :H, :D])
        return torch.stack(res)

    ref = finals({"bf16": orig}, ["bf16"] * STEPS)
    allw = torch.cat([w.float().abs().flatten() for w in orig])
    thr = allw.kthvalue(int(allw.numel() * 0.99)).values.item()
    norm = sum((w.float() ** 2).sum().item() for w in orig)
    del allw
    results = {}
    for method in METHODS:
        with torch.no_grad():
            recs = [fit(w.float(), method) for w in orig]
            bank = {b: [r[b].to(w.dtype) for r, w in zip(recs, orig)] for b in (2, 3, 4)}
            mse = {b: sum(((r[b] - w.float()) ** 2).sum().item() for r, w in zip(recs, orig)) / norm for b in (2, 3, 4)}
            top = {b: sum((((r[b] - w.float()) ** 2) * (w.float().abs() >= thr)).sum().item() for r, w in zip(recs, orig))
                   / sum(((w.float() ** 2) * (w.float().abs() >= thr)).sum().item() for w in orig) for b in (2, 3, 4)}
        del recs
        cur["k"] = None
        row = {"rel_mse": mse, "top1pct_rel_err": top}
        for name, sched in [("4bit", [4] * 10), ("3bit", [3] * 10), ("2bit", [2] * 10), ("2222222224", [2] * 9 + [4])]:
            row[name] = (finals(bank, sched) - ref).abs().mean().item()
        results[method] = row
        print(f"{method:8s} action_err 4b={row['4bit']:.4f} 3b={row['3bit']:.4f} 2b={row['2bit']:.4f} sched2.2={row['2222222224']:.4f} | "
              f"rel_mse 4/3/2={mse[4]:.3f}/{mse[3]:.3f}/{mse[2]:.3f} | top1% err 4/3/2={top[4]:.3f}/{top[3]:.3f}/{top[2]:.3f}", flush=True)
        del bank
        json.dump(results, open(f"eval_logs/quant9/bcq_obj_{'_'.join(METHODS)}.json", "w"), indent=1)
    with torch.no_grad():
        for m, w in zip(lin, orig):
            m.weight.data.copy_(w)
    print("saved", flush=True)
