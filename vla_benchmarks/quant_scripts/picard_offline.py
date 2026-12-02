"""Offline test of Picard iteration (ParaDiGMS, arXiv 2305.16317) on pi0.5's 10-step Euler flow sampler.

Sequential:  x_{i+1} = x_i - dt * v(x_i, t_i),  t_i = 1 - i/10, dt = 0.1, i = 0..9
Picard:      guess x_i^0 = x_0 for all i; each iteration evaluates v(x_i^k, t_i) for all 10 i in ONE batched
             expert forward (batch 10, shared prefix KV), then x_{i+1}^{k+1} = x_0 - dt * sum_{j<=i} v_j^k.
             After k iterations the first k points are exact, so k = 10 reproduces the sequential result.
Stopping:    after iteration k, stop when max_i rms(x_i^{k+1} - x_i^k) over the 7 real action dims <= tol.
Error:       mean |a - a_seq| over the first 10 actions x 7 dims (normalized space), a_seq = batch-1 sequential
             (reference anchors from earlier runs: ~0.06 kept LIBERO SR, ~0.089 cost 7 pt).
Same 347 frames and base noise (generator seed = frame index) as early_exit_trace.py. No lerobot code is modified.
Outputs eval_logs/picard/: err_by_iter.npy (frame, 10), conv_by_iter.npy (frame, 10), summary.json, latency.json
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g> uv run python vla_benchmarks/quant_scripts/picard_offline.py [model]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
OUT = Path("eval_logs/picard")
OUT.mkdir(parents=True, exist_ok=True)
dev, T, DT, NEXEC = "cuda", 10, 0.1, 10
TOLS = (0.1, 0.05, 0.02, 0.01, 0.005)
policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
H, AD = cfg.chunk_size, cfg.max_action_dim
samples = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)["samples"]
ts = torch.tensor([1.0 - i / T for i in range(T)], dtype=torch.float32, device=dev)


def prefix(batch, reps):
    images, img_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    embs, pad, att = model.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                                        batch[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks)
    if reps > 1:
        embs, pad, att = embs.expand(reps, -1, -1).contiguous(), pad.expand(reps, -1), att.expand(reps, -1)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
        position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
    return pad, pkv


def sequential(pad1, pkv1, x0):
    x = x0
    for i in range(T):
        x = x - DT * model.denoise_step(prefix_pad_masks=pad1, past_key_values=pkv1, x_t=x, timestep=ts[i:i + 1])
    return x


def picard_iter(padB, pkvB, x0, X):
    """X: (T, H, AD) current guesses x_0..x_9 -> new guesses (x_0 fixed) and x_10."""
    V = model.denoise_step(prefix_pad_masks=padB, past_key_values=pkvB, x_t=X, timestep=ts)   # (T, H, AD)
    cum = x0 - DT * torch.cumsum(V, 0)                                                       # x_1..x_10
    return torch.cat([x0, cum[:-1]], 0), cum[-1:]


err = np.zeros((len(samples), T), dtype=np.float32)      # action error of x_10 estimate after k = 1..10 iterations
conv = np.zeros((len(samples), T), dtype=np.float32)     # max_i rms change of the guesses at iteration k
floor = np.zeros(len(samples), dtype=np.float32)         # batch-10 numerics: picard k=10 vs batch-1 sequential
t0 = time.time()
with torch.no_grad():
    for f, smp in enumerate(samples):
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
        pad1, pkv1 = prefix(batch, 1)
        padB, pkvB = prefix(batch, T)
        g = torch.Generator(device=dev).manual_seed(f)
        x0 = torch.randn(1, H, AD, device=dev, generator=g)
        ref = sequential(pad1, pkv1, x0)[0, :NEXEC, :7].float()
        X = x0.expand(T, -1, -1).clone()
        for k in range(T):
            Xn, x10 = picard_iter(padB, pkvB, x0, X)
            conv[f, k] = float((Xn - X)[:, :, :7].float().pow(2).mean((1, 2)).sqrt().max())
            err[f, k] = float((x10[0, :NEXEC, :7].float() - ref).abs().mean())
            X = Xn
        floor[f] = err[f, -1]
        if f % 50 == 0:
            print(f"[{f + 1}/{len(samples)}] {time.time() - t0:.0f}s  err by k: "
                  + " ".join(f"{e:.3f}" for e in err[f]), flush=True)
np.save(OUT / "err_by_iter.npy", err)
np.save(OUT / "conv_by_iter.npy", conv)

# stopping rule: first k (1-based) whose update change <= tol; the returned estimate is the one from iteration k
summary = {"frames": len(samples), "mean_err_by_fixed_k": [round(float(e), 4) for e in err.mean(0)],
           "p90_err_by_fixed_k": [round(float(e), 4) for e in np.percentile(err, 90, 0)],
           "numeric_floor_k10_mean": round(float(floor.mean()), 5), "tol": {}}
for tol in TOLS:
    K = np.array([next((k + 1 for k in range(T) if conv[f, k] <= tol), T) for f in range(len(samples))])
    e = err[np.arange(len(samples)), K - 1]
    summary["tol"][str(tol)] = {"mean_K": round(float(K.mean()), 2), "max_K": int(K.max()),
                                "K_hist": np.bincount(K, minlength=T + 1)[1:].tolist(),
                                "mean_err": round(float(e.mean()), 4), "p90_err": round(float(np.percentile(e, 90)), 4)}

# latency (CUDA events): prefix, one batch-1 step, one batch-10 step
def timeit(fn, n=30):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ms = []
    for _ in range(n):
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ms.append(a.elapsed_time(b))
    return float(np.median(ms))


with torch.no_grad():
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in samples[0]["batch"].items()}
    pad1, pkv1 = prefix(batch, 1)
    padB, pkvB = prefix(batch, T)
    x0 = torch.randn(1, H, AD, device=dev)
    X = x0.expand(T, -1, -1).clone()
    lat = {"prefix_ms": timeit(lambda: prefix(batch, 1)),
           "step_b1_ms": timeit(lambda: model.denoise_step(prefix_pad_masks=pad1, past_key_values=pkv1, x_t=x0,
                                                           timestep=ts[:1])),
           "step_b10_ms": timeit(lambda: picard_iter(padB, pkvB, x0, X)),
           "sequential_10_ms": timeit(lambda: sequential(pad1, pkv1, x0), n=10)}
lat["gpu"] = torch.cuda.get_device_name()
summary["latency"] = lat
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
