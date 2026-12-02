"""AWQ-style activation-aware scaling for nested schemes (int4 shift, prog BCQ) on the pi0.5 action expert.

Per expert linear, input-channel scale s_j = mean|x_j|^beta (normalized), quantize W*diag(s), use Q(W*diag(s))*diag(1/s)
(1/s folds into the preceding op, so storage/datapath are unchanged). One s per layer is shared by all widths
(nested), beta chosen per layer from a grid by the summed relative output error ||(W - W_hat) X|| over widths 4/3/2.
Calibration: libero_spatial/object/goal tasks 3-9 (21 initial observations), all 10 denoising steps.
Evaluation: offline action error on the usual 12 observations (tasks 0-2 of the 4 suites), 4 noise seeds.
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
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]',
              "task_ids = list(range(10))"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
G = 256
BETAS = [i / 10 for i in range(11)]
N_CALIB_TOK = 4096
named = [(n, m) for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
         if n.split(".")[-1] in TARGETS]
orig = {n: m.weight.data.clone() for n, m in named}


def tid(name):
    return int(name.split("[")[1].rstrip("]"))


calib_obs = [(n, r) for n, r in observations if not n.startswith("libero_10") and tid(n) >= 3]
eval_obs = [(n, r) for n, r in observations if tid(n) <= 2]
print(f"calibration observations: {len(calib_obs)}, evaluation observations: {len(eval_obs)}", flush=True)

# ---- calibration: per-channel mean |x| and a token subsample per linear, over all denoising steps
absmean, count, samples = {}, {}, {n: [] for n, _ in named}
capture = {"on": False}


def mk_hook(name):
    def fn(_, inp):
        if not capture["on"]:
            return
        x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
        absmean[name] = absmean.get(name, 0) + x.abs().sum(0)
        count[name] = count.get(name, 0) + x.shape[0]
        samples[name].append(x[torch.randperm(x.shape[0], device=x.device)[:8]].half().cpu())
    return fn


hooks = [m.register_forward_pre_hook(mk_hook(n)) for n, m in named]
with torch.inference_mode():
    for _, raw in calib_obs:
        pad, pkv = prefix(pre(env_pre(dict(raw))))
        for sd in (10, 11):
            noise = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(sd))
            capture["on"] = True
            run(pad, pkv, noise, "full")
            capture["on"] = False
for h in hooks:
    h.remove()
X = {n: torch.cat(samples[n])[:N_CALIB_TOK] for n, _ in named}  # CPU fp16, moved per layer
xmean = {n: absmean[n] / count[n] for n, _ in named}
del samples
print(f"calibration tokens per linear: {X[named[0][0]].shape[0]}", flush=True)


def scaled(w, s, method):
    return {m: r / s for m, r in nested(w * s, method, G).items()}


def out_err(w, recon, x):
    y = x @ w.T
    return sum(((x @ (r - w).T).norm() / y.norm()).item() for r in recon.values())


# ---- per-layer beta search, separately for each method
chosen = {}
for method in ("shift", "prog"):
    chosen[method] = {}
    for n, mod in named:
        w = orig[n].float()
        xn = X[n].to(dev).float()
        best = None
        for b in BETAS:
            s = xmean[n].clamp_min(1e-6) ** b
            s = s / (s.max() * s.min()).sqrt()
            e = out_err(w, scaled(w, s[None, :], method), xn)
            if best is None or e < best[0]:
                best = (e, b)
        chosen[method][n] = best[1]
    bs = list(chosen[method].values())
    print(f"{method}: chosen beta mean={sum(bs) / len(bs):.2f}, "
          f"hist={[bs.count(b) for b in BETAS]}", flush=True)

# ---- offline action error on the evaluation observations
SEEDS, H, D = 4, 10, 7
prep = []
for _, raw in eval_obs:
    with torch.inference_mode():
        pad, pkv = prefix(pre(env_pre(dict(raw))))
    noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]
    prep.append((pad, pkv, noises))
with torch.inference_mode():
    refs = [[run(pad, pkv, n, "full") for n in noises] for pad, pkv, noises in prep]


def evaluate():
    with torch.inference_mode():
        errs = [(run(pad, pkv, n, "full")[0, :H, :D] - r[0, :H, :D]).abs().mean().item()
                for (pad, pkv, noises), rr in zip(prep, refs) for n, r in zip(noises, rr)]
    return sum(errs) / len(errs)


results = []
for method in ("shift", "prog"):
    for awq in (False, True):
        with torch.no_grad():
            recon = {}
            for n, _ in named:
                w = orig[n].float()
                if awq:
                    s = xmean[n].clamp_min(1e-6) ** chosen[method][n]
                    s = (s / (s.max() * s.min()).sqrt())[None, :]
                    recon[n] = scaled(w, s, method)
                else:
                    recon[n] = nested(w, method, G)
        for m in WIDTHS:
            with torch.no_grad():
                for n, mod in named:
                    mod.weight.data.copy_(recon[n][m].to(mod.weight.dtype))
            e = evaluate()
            results.append(dict(method=method, awq=awq, bits=m, err=e))
            print(f"{method:6s} {'+AWQ' if awq else '    '} {m}bit  action_err={e:.4f}", flush=True)
        del recon
with torch.no_grad():
    for n, mod in named:
        mod.weight.data.copy_(orig[n])
json.dump({"results": results, "beta": chosen}, open("eval_logs/quant4/awq_bcq.json", "w"), indent=1)
print("saved eval_logs/quant4/awq_bcq.json", flush=True)
