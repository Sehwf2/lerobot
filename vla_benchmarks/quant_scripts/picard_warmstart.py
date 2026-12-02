"""Picard iteration on pi0.5 with better initial guesses (warm start) than x_i^0 = x_0 (picard_offline.py).

pi0.5's flow path is nearly straight, x_t ~= t * noise + (1 - t) * a, so given an action estimate a_hat the guess
x_i^0 = t_i * x_0 + (1 - t_i) * a_hat (real 7 dims; padded dims keep x_0, they stay ~= noise) should make the drifts
at the guess ~= the drifts on the true path, i.e. fewer iterations (Proposition 1 of ParaDiGMS).
Initializations:
  zero     x_i^0 = x_0                                      (paper / picard_offline.py baseline)
  prev     a_hat = previous inference's final chunk of the same episode shifted by the 10 executed actions
           (last action repeated), i.e. a temporal warm start; costs nothing
  onestep  a_hat = x_0 - v(x_0, 1): one extra batch-1 forward (counted as +1 sequential forward)
  oracle   a_hat = the sequential result itself (upper bound on what any a_hat can give)
Frames are consecutive inferences (step spacing 10) of the rollouts in eval_logs/quant13/rollouts_bf16.pt; the first
inference of every episode has no previous chunk and is excluded from all statistics (same frames for every init).
Error = mean |a - a_seq| over the first 10 actions x 7 dims; K = first iteration whose update change <= tol.
Outputs eval_logs/picard/warmstart_summary.json, warmstart_err.npy (init, frame, k).
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g> uv run python vla_benchmarks/quant_scripts/picard_warmstart.py [model]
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
dev, T, DT, NEXEC, AREAL = "cuda", 10, 0.1, 10, 7
TOLS = (0.05, 0.02, 0.01)
INITS = ("zero", "prev", "onestep", "oracle")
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


def step(pad, pkv, x, t):
    return model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=t)


def line_guess(x0, a_hat):
    """(T, H, AD): x_i = t_i x0 + (1 - t_i) a_hat on the real dims, x0 on the padded dims."""
    X = x0.expand(T, -1, -1).clone()
    t = ts[:, None, None]
    X[:, :, :AREAL] = t * x0[:, :, :AREAL] + (1 - t) * a_hat[None, :, :AREAL]
    return X


def run_picard(padB, pkvB, x0, X, ref):
    err, conv = np.zeros(T, np.float32), np.zeros(T, np.float32)
    for k in range(T):
        V = step(padB, pkvB, X, ts)
        cum = x0 - DT * torch.cumsum(V, 0)
        Xn = torch.cat([x0, cum[:-1]], 0)
        conv[k] = float((Xn - X)[:, :, :AREAL].float().pow(2).mean((1, 2)).sqrt().max())
        err[k] = float((cum[-1, :NEXEC, :AREAL].float() - ref).abs().mean())
        X = Xn
    return err, conv


n = len(samples)
prev_of = [None] * n
for f in range(1, n):
    a, b = samples[f], samples[f - 1]
    if (a["suite"], a["episode"]) == (b["suite"], b["episode"]) and a["step"] == b["step"] + 10:
        prev_of[f] = f - 1
ERR = np.full((len(INITS), n, T), np.nan, np.float32)
CONV = np.full((len(INITS), n, T), np.nan, np.float32)
final = [None] * n
t0 = time.time()
with torch.no_grad():
    for f, smp in enumerate(samples):
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
        pad1, pkv1 = prefix(batch, 1)
        padB, pkvB = prefix(batch, T)
        g = torch.Generator(device=dev).manual_seed(f)
        x0 = torch.randn(1, H, AD, device=dev, generator=g)
        x = x0
        for i in range(T):
            v = step(pad1, pkv1, x, ts[i:i + 1])
            if i == 0:
                v0 = v
            x = x - DT * v
        final[f] = x[0]
        ref = x[0, :NEXEC, :AREAL].float()
        if prev_of[f] is None:
            continue
        p = final[prev_of[f]]
        a_prev = torch.cat([p[NEXEC:], p[-1:].expand(NEXEC, -1)], 0)
        guesses = {"zero": x0.expand(T, -1, -1).clone(), "prev": line_guess(x0, a_prev),
                   "onestep": line_guess(x0, (x0 - v0)[0]), "oracle": line_guess(x0, x[0])}
        for j, name in enumerate(INITS):
            ERR[j, f], CONV[j, f] = run_picard(padB, pkvB, x0, guesses[name], ref)
        if f % 50 == 1:
            print(f"[{f + 1}/{n}] {time.time() - t0:.0f}s " + " | ".join(
                f"{nm}: " + " ".join(f"{e:.3f}" for e in ERR[j, f, :6]) for j, nm in enumerate(INITS)), flush=True)

ok = np.array([p is not None for p in prev_of])
np.save(OUT / "warmstart_err.npy", ERR)
np.save(OUT / "warmstart_conv.npy", CONV)
lat = json.load(open(OUT / "summary.json"))["latency"]
summary = {"frames_used": int(ok.sum()), "frames_total": n, "latency_ms_rtx5090_eager": lat, "init": {}}
for j, name in enumerate(INITS):
    e, c = ERR[j, ok], CONV[j, ok]
    d = {"mean_err_by_fixed_k": [round(float(x), 4) for x in e.mean(0)],
         "p90_err_by_fixed_k": [round(float(x), 4) for x in np.percentile(e, 90, 0)]}
    extra = 1 if name == "onestep" else 0
    for tol in TOLS:
        K = np.array([next((k + 1 for k in range(T) if c[f, k] <= tol), T) for f in range(len(c))])
        ee = e[np.arange(len(e)), K - 1]
        d[f"tol{tol}"] = {"mean_K": round(float(K.mean()), 2), "max_K": int(K.max()),
                          "K_hist": np.bincount(K, minlength=T + 1)[1:].tolist(),
                          "mean_err": round(float(ee.mean()), 4), "p90_err": round(float(np.percentile(ee, 90)), 4),
                          "est_expert_ms": round(float(K.mean() * lat["step_b10_ms"] + extra * lat["step_b1_ms"]), 1)}
    summary["init"][name] = d
summary["sequential_expert_ms"] = round(lat["sequential_10_ms"], 1)
json.dump(summary, open(OUT / "warmstart_summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
