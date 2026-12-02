"""SIS-weighted BCQ (step-importance-weighted activation Hessian), nested 4/3/2-bit, per output channel.

H = sum_t s_t X_t^T X_t per linear input (X_t: expert-linear inputs at denoising step t on calibration
observations), s_t = stage-1 single-step sensitivity (2-bit at step t only), normalized to mean 1 ("SIS").
Format as rbcq.py: w_hat = c + sum_i alpha_i b_i, c = mid-range, bits by successive sign of the residual (nested).
Variants (u = w - c per row; lambda = 0.5 / 0.3 / 0.2 for 2 / 3 / 4 bits):
  A_fullH_sis   alternating: bits from alpha, then alpha = argmin sum_m lambda_m (u - B_m a)^T H (u - B_m a)  (closed form)
  C_fullH_unif  same with s_t = 1
  B_diagH_sis   same with diag(H)
  D_diagH_sis_range   B, then alphas rescaled so the outer level stays at 15/16 R (range anchor)
  E_diagH_sis_L6      per-row choice from the bcq_objectives candidate set minimizing sum_j H_jj |e_j|^6
  ref_r175, ref_p6, ref_searched (per-cell p from eval_logs/quant10/search.json)
Calibration: tasks 3-5 of the 4 suites x 2 seeds; evaluation: tasks 0-2 x 4 seeds (offline action error).
Usage: sis_bcq.py <comma-separated variants>
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import bcq_objectives as bo  # noqa: E402
from rbcq import rbcq  # noqa: E402

VARIANTS = sys.argv[1].split(",")
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = list(range(6))"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUP_OF = {"q_proj": "q", "k_proj": "kv", "v_proj": "kv", "o_proj": "o", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
INPUT_OF = {"q_proj": "attn", "k_proj": "attn", "v_proj": "attn", "o_proj": "o", "gate_proj": "mlp", "up_proj": "mlp", "down_proj": "down"}
named = [(int(n.split(".")[0]), n.split(".")[-1], m)
         for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
orig = [m.weight.data.clone() for _, _, m in named]
LAMBDA = {2: 0.5, 3: 0.3, 4: 0.2}
DT = -1.0 / STEPS
H_, D_ = 10, 7


def tid(n):
    return int(n.split("[")[1].rstrip("]"))


def prep_of(obs, seeds, seed0=0):
    out = []
    for _, raw in obs:
        with torch.inference_mode():
            pad, pkv = prefix(pre(env_pre(dict(raw))))
        out.append((pad, pkv, [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(seed0 + s)) for s in range(seeds)]))
    return out


CAL = prep_of([o for o in observations if tid(o[0]) >= 3], 2, seed0=10)
EVAL = prep_of([o for o in observations if tid(o[0]) <= 2], 4)

# ---- step importance (SIS) from stage 1
s1 = json.load(open("eval_logs/quant5/step_sens_rbcq175c_main.json"))["2bit"]["single_step_err"]
SIS = torch.tensor(s1) / (sum(s1) / len(s1))
print("SIS (normalized):", [round(v, 2) for v in SIS.tolist()], flush=True)

# ---- collect H per (layer, input kind), weighted and unweighted
need_unif = any("unif" in v for v in VARIANTS)
Hs, Hu = {}, {}
state = {"step": None}
hooks = []
for L, kind, m in named:
    if kind not in ("q_proj", "o_proj", "gate_proj", "down_proj"):
        continue
    key = (L, INPUT_OF[kind])

    def fn(_, inp, key=key):
        s = state["step"]
        if s is None:
            return
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
        g = x.T @ x
        Hs[key] = Hs.get(key, 0) + SIS[s].item() * g
        if need_unif:
            Hu[key] = Hu.get(key, 0) + g
    hooks.append(m.register_forward_pre_hook(fn))
with torch.inference_mode():
    for pad, pkv, noises in CAL:
        for n in noises:
            x = n.clone()
            for s in range(STEPS):
                state["step"] = s
                v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
                x = x + DT * v
            state["step"] = None
for h in hooks:
    h.remove()
print(f"collected H for {len(Hs)} linear inputs", flush=True)


def codes(u, alphas):
    """u [G, n]; alphas [G, 4] -> bits [G, n, 4] by successive sign (nested)."""
    res, B = u, []
    for i in range(4):
        b = torch.where(res >= 0, 1.0, -1.0)
        B.append(b)
        res = res - alphas[:, i : i + 1] * b
    return torch.stack(B, -1)


def recon(c, B, a):
    return {m: c + (B[..., :m] * a[:, None, :m]).sum(-1) for m in (2, 3, 4)}


@torch.no_grad()
def fit_H(w, H, diag, iters=8, range_anchor=False):
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    c, R = (lo + hi) / 2, ((hi - lo) / 2).clamp_min(1e-12)
    u = w - c
    r = 1.75
    a = (R * (15 / 16) * torch.tensor([r ** 3, r ** 2, r, 1.0], device=w.device) / (r ** 3 + r ** 2 + r + 1)).float()
    h = torch.diagonal(H) if diag else None
    for _ in range(iters):
        B = codes(u, a)
        A = torch.zeros(w.shape[0], 4, 4, device=w.device)
        bvec = torch.zeros(w.shape[0], 4, device=w.device)
        for m, lam in LAMBDA.items():
            Bm = torch.zeros_like(B)
            Bm[..., :m] = B[..., :m]
            HB = Bm * h[None, :, None] if diag else torch.einsum("ij,rjk->rik", H, Bm)
            A += lam * Bm.transpose(1, 2) @ HB
            bvec += lam * (HB.transpose(1, 2) @ u[..., None])[..., 0]
        A += 1e-6 * A.diagonal(dim1=1, dim2=2).mean(-1)[:, None, None] * torch.eye(4, device=w.device)
        a = torch.linalg.solve(A, bvec[..., None])[..., 0]
        if range_anchor:
            a = a.abs() * (R * 15 / 16) / a.abs().sum(-1, keepdim=True).clamp_min(1e-12)
    B = codes(u, a)
    return recon(c, B, a)


@torch.no_grad()
def fit_E(w, h):
    """per-row candidate choice minimizing sum_j h_j |e_j|^6 (h = diag of SIS-weighted H, normalized)."""
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    c, R = (lo + hi) / 2, ((hi - lo) / 2).clamp_min(1e-12)
    u = (w - c) / R
    hn = (h / h.mean())[None, :]
    best_l = torch.full((w.shape[0],), float("inf"), device=w.device)
    best_a = torch.zeros(w.shape[0], 4, device=w.device)
    for o in bo.OUTER:
        for s in bo.SHAPES:
            a = (s * o).to(w.device)
            rec = bo.codes(u, a)
            l_ = sum(LAMBDA[m] * (hn * (u - rec[m]).abs().pow(6)).sum(-1) for m in (2, 3, 4))
            upd = l_ < best_l
            best_l = torch.where(upd, l_, best_l)
            best_a[upd] = a
    a = best_a * R  # alphas in weight units; bits from the un-normalized residual
    return recon(c, codes(w - c, a), a)


searched = json.load(open("eval_logs/quant10/search.json"))["cellrule"]


def build(variant):
    out = []
    for (L, kind, _), w0 in zip(named, orig):
        w = w0.float()
        key = (L, INPUT_OF[kind])
        if variant == "ref_r175":
            out.append(rbcq(w, 1.75, 0))
        elif variant == "ref_p6":
            out.append(bo.fit(w, "B_p6"))
        elif variant == "ref_searched":
            out.append(bo.fit(w, searched[f"{GROUP_OF[kind]}|{L // 3}"]))
        elif variant == "A_fullH_sis":
            out.append(fit_H(w, Hs[key], diag=False))
        elif variant == "C_fullH_unif":
            out.append(fit_H(w, Hu[key], diag=False))
        elif variant == "B_diagH_sis":
            out.append(fit_H(w, Hs[key], diag=True))
        elif variant == "D_diagH_sis_range":
            out.append(fit_H(w, Hs[key], diag=True, range_anchor=True))
        elif variant == "E_diagH_sis_L6":
            out.append(fit_E(w, torch.diagonal(Hs[key])))
        else:
            raise ValueError(variant)
    return {b: [r[b].to(w0.dtype) for r, w0 in zip(out, orig)] for b in (2, 3, 4)}


cur = {"k": None}


def setw(bank, k):
    if cur["k"] != k:
        with torch.no_grad():
            for (_, _, m), w in zip(named, bank[k] if k != "bf16" else orig):
                m.weight.data.copy_(w)
        cur["k"] = k


def finals(prep, bank, sched):
    res = []
    with torch.inference_mode():
        for pad, pkv, noises in prep:
            for n in noises:
                x = n.clone()
                for s in range(STEPS):
                    setw(bank, sched[s])
                    v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
                    x = x + DT * v
                res.append(x[0, :H_, :D_])
    return torch.stack(res)


ref = finals(EVAL, None, ["bf16"] * STEPS)
results = {}
for variant in VARIANTS:
    bank = build(variant)
    cur["k"] = None
    row = {name: (finals(EVAL, bank, sched) - ref).abs().mean().item()
           for name, sched in [("4bit", [4] * 10), ("3bit", [3] * 10), ("2bit", [2] * 10), ("2222222224", [2] * 9 + [4])]}
    row["J"] = 0.5 * row["2bit"] + 0.3 * row["3bit"] + 0.2 * row["4bit"]
    results[variant] = row
    print(f"{variant:20s} 4b={row['4bit']:.4f} 3b={row['3bit']:.4f} 2b={row['2bit']:.4f} sched2.2={row['2222222224']:.4f} J={row['J']:.4f}", flush=True)
    del bank
    json.dump(results, open(f"eval_logs/quant11/sis_{'_'.join(VARIANTS)}.json", "w"), indent=1)
setw(None, "bf16")
print("saved", flush=True)
