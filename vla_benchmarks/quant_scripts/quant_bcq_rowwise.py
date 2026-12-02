"""BCQ vs uniform group quantization for the pi0.5 action expert (weight-only fake quant), offline.

Error = mean |a - a_bf16| over the first 10 actions (normalized units), 12 LIBERO observations x 4 seeds.
Effective bits include 16-bit scale/bias overhead per group.
"""

import itertools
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
linears = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
           if n.split(".")[-1] in TARGETS]
orig = [m.weight.data.clone() for m in linears]


def rtn(w, q, sym):
    if sym:
        s = w.abs().amax(-1, keepdim=True).clamp_min(1e-12) / (2 ** (q - 1) - 1)
        return torch.clamp(torch.round(w / s), -(2 ** (q - 1)), 2 ** (q - 1) - 1) * s
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    s = ((hi - lo) / (2**q - 1)).clamp_min(1e-12)
    return torch.clamp(torch.round((w - lo) / s), 0, 2**q - 1) * s + lo


def bcq(w, q, alt, bias, iters=15):
    """w: [G, g]. Returns BCQ reconstruction sum_i a_i b_i (+ z)."""
    z = w.mean(-1, keepdim=True) if bias else torch.zeros_like(w[:, :1])
    r = w - z
    B, A = [], []
    for _ in range(q):  # greedy init
        b = torch.where(r >= 0, 1.0, -1.0)
        a = r.abs().mean(-1, keepdim=True)
        B.append(b), A.append(a)
        r = r - a * b
    B = torch.stack(B, -1)  # [G, g, q]
    A = torch.cat(A, -1)  # [G, q]
    if not alt:
        return (B * A[:, None, :]).sum(-1) + z
    combos = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=q)), device=w.device)  # [2^q, q]
    for _ in range(iters):
        # scales (+ bias) by least squares given bits
        X = torch.cat([B, torch.ones_like(B[..., :1])], -1) if bias else B  # [G, g, q(+1)]
        XtX = X.transpose(1, 2) @ X + 1e-6 * torch.eye(X.shape[-1], device=w.device)
        sol = torch.linalg.solve(XtX, X.transpose(1, 2) @ w[..., None])[..., 0]
        A, z = (sol[:, :q], sol[:, q:]) if bias else (sol, torch.zeros_like(w[:, :1]))
        # bits by nearest representable value given scales
        levels = combos @ A.T  # [2^q, G]
        idx = ((w - z)[..., None] - levels.T[:, None, :]).abs().argmin(-1)  # [G, g]
        B = combos[idx]  # [G, g, q]
    return (B * A[:, None, :]).sum(-1) + z


def quantize(w, method, q, g):
    out, inp = w.shape
    g = inp if g == 0 else g  # g == 0 -> per output channel (whole row)
    wg = w.float().reshape(-1, g)
    if method == "rtn_sym":
        r = rtn(wg, q, True)
    elif method == "rtn_asym":
        r = rtn(wg, q, False)
    else:
        r = bcq(wg, q, alt=method != "bcq_greedy", bias=method == "bcq_alt_z")
    return r.reshape(out, inp)


def eff_bits(method, q, g):
    n16 = {"rtn_sym": 1, "rtn_asym": 2, "bcq_greedy": q, "bcq_alt": q, "bcq_alt_z": q + 1}[method]
    tot = sum(w.numel() for w in orig)
    groups = sum(w.shape[0] * (w.shape[1] // (w.shape[1] if g == 0 else g)) for w in orig)
    return q + 16 * n16 * groups / tot


def apply(method, q, g):
    with torch.no_grad():
        for m, w in zip(linears, orig):
            m.weight.data.copy_(w if method == "bf16" else quantize(w, method, q, g).to(w.dtype))


@torch.no_grad()
def run_all(pad, pkv, n):
    return run(pad, pkv, n, "full")


SEEDS, H, D = 4, 10, 7
prep = []
for name, raw in observations:
    batch = pre(env_pre(dict(raw)))
    with torch.inference_mode():
        pad, pkv = prefix(batch)
    noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]
    prep.append((pad, pkv, noises))

apply("bf16", 0, 0)
with torch.inference_mode():
    refs = [[run_all(pad, pkv, n) for n in noises] for pad, pkv, noises in prep]

configs = [(m, q, 0) for q in (2, 3, 4) for m in ("rtn_sym", "rtn_asym", "bcq_greedy", "bcq_alt", "bcq_alt_z")]
results = []
print(f"{'method':11s} {'q':>2s} {'g(0=row)':>4s} {'eff bits':>8s} {'w-MSE x1e6':>10s} {'action err':>10s}")
for method, q, g in configs:
    apply(method, q, g)
    wmse = sum(((m.weight.data.float() - w.float()) ** 2).sum().item() for m, w in zip(linears, orig)) / sum(w.numel() for w in orig)
    with torch.inference_mode():
        errs = [(run_all(pad, pkv, n)[0, :H, :D] - r[0, :H, :D]).abs().mean().item()
                for (pad, pkv, noises), rr in zip(prep, refs) for n, r in zip(noises, rr)]
    e = sum(errs) / len(errs)
    results.append(dict(method=method, q=q, g=g, eff_bits=eff_bits(method, q, g), wmse=wmse, err=e))
    print(f"{method:11s} {q:2d} {g:4d} {eff_bits(method, q, g):8.3f} {wmse * 1e6:10.3f} {e:10.4f}", flush=True)
apply("bf16", 0, 0)
nat = [(rr[i][0, :H, :D] - rr[j][0, :H, :D]).abs().mean().item() for rr in refs for i in range(SEEDS) for j in range(i + 1, SEEDS)]
print(f"natural seed-to-seed variation: {sum(nat) / len(nat):.4f}")
json.dump(results, open("eval_logs/quant/analysis/bcq_offline_rowwise.json", "w"), indent=1)
