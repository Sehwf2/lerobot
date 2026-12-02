"""Sensitivity of pi0.5's flow to a tiny perturbation of the initial noise, as an uncertainty signal.

For each recorded LIBERO frame: base noise eps; perturbed eps + sigma * delta (delta ~ N(0, I), K draws per sigma).
The sampler is the unmodified lerobot Euler loop (10 steps). Recorded per run:
  - per step: cosine(v, v') of the predicted velocity (7 real dims x 50 tokens). v ~ (x - action) contains the noise
    itself, so this cosine is inflated; the meaningful direction is x0hat = x - t v (predicted clean chunk):
    |x0hat - x0hat'| per step
  - final: |a - a'| over the first 10 actions x 7 dims (normalized), sensitivity S = |a - a'| / sigma, per action dim
Validation of "sensitive = uncertain": spread = mean pairwise |a_i - a_j| over M independent noises (multimodality
proxy); Spearman correlation of S (per sigma) with the spread across frames; S along each episode's timeline.
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    uv run python vla_benchmarks/quant_scripts/noise_sensitivity.py [model] [frame_stride]
"""

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 1
OUT = Path("eval_logs/noise_sensitivity")
OUT.mkdir(parents=True, exist_ok=True)
dev, STEPS, NA = "cuda", 10, 10
SIGMAS, K, M = (0.01, 0.05, 0.1), 4, 8
DIMS = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]

policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
H, AD = cfg.chunk_size, cfg.max_action_dim


@torch.no_grad()
def prefix(batch):
    images, img_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    embs, pad, att = model.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                        states, state_masks)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
        position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
    return pad, pkv


@torch.no_grad()
def trace(pad, pkv, noise):
    """Unmodified Euler loop; returns per-step v and x0hat (7 real dims) and the final chunk."""
    x, vs, x0s = noise.clone(), [], []
    for s in range(STEPS):
        t = 1.0 - s / STEPS
        v = model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x,
                               timestep=torch.full((1,), t, dtype=torch.float32, device=dev))
        vs.append(v[0, :, :7].float())
        x0s.append((x - t * v)[0, :, :7].float())
        x = x - v / STEPS
    return torch.stack(vs), torch.stack(x0s), x[0, :NA, :7].float()


def cos(a, b):
    return torch.nn.functional.cosine_similarity(a.flatten(1), b.flatten(1), dim=1)    # per step


data = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)
samples = data["samples"][::STRIDE]
F, NS = len(samples), len(SIGMAS)
S = np.zeros((F, NS))                    # sensitivity |da| / sigma (mean over K draws)
S_dim = np.zeros((F, NS, 7))
vcos = np.zeros((F, NS, STEPS))          # cosine(v, v') per step
x0d = np.zeros((F, NS, STEPS))           # |x0hat - x0hat'| per step
spread = np.zeros(F)
spread_dim = np.zeros((F, 7))
meta = []
t0 = time.time()
for i, smp in enumerate(samples):
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
    pad, pkv = prefix(batch)
    g = torch.Generator(device=dev).manual_seed(i)
    eps = torch.randn(1, H, AD, device=dev, generator=g)
    v0, x00, a0 = trace(pad, pkv, eps)
    for j, sg in enumerate(SIGMAS):
        for k in range(K):
            d = torch.randn(1, H, AD, device=dev, generator=g)
            v1, x01, a1 = trace(pad, pkv, eps + sg * d)
            S[i, j] += float((a1 - a0).abs().mean()) / sg / K
            S_dim[i, j] += (a1 - a0).abs().mean(0).cpu().numpy() / sg / K
            vcos[i, j] += cos(v0, v1).cpu().numpy() / K
            x0d[i, j] += (x01 - x00).abs().mean((1, 2)).cpu().numpy() / K
    finals = [a0] + [trace(pad, pkv, torch.randn(1, H, AD, device=dev, generator=g))[2] for _ in range(M - 1)]
    A = torch.stack(finals)                                              # (M, 10, 7)
    pd = (A[:, None] - A[None]).abs()                                    # (M, M, 10, 7)
    iu = torch.triu_indices(M, M, 1)
    spread[i] = float(pd[iu[0], iu[1]].mean())
    spread_dim[i] = pd[iu[0], iu[1]].mean((0, 1)).cpu().numpy()
    ep = data["episodes"][smp["episode"]]
    meta.append({"episode": smp["episode"], "task_id": smp["task_id"], "step": smp["step"], "ep_len": ep["steps"]})
    if i % 25 == 0:
        print(f"[{i + 1}/{F}] {time.time() - t0:.0f}s  S(sigma=0.01) {S[:i + 1, 0].mean():.3f}  spread {spread[:i + 1].mean():.4f}",
              flush=True)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


rho = [spearman(S[:, j], spread) for j in range(NS)]
rho_s_sig = [spearman(S[:, j], S[:, -1]) for j in range(NS)]
frac = np.array([m["step"] / m["ep_len"] for m in meta])
top = np.argsort(-S[:, 0])[:6]
summary = {
    "frames": F, "sigmas": SIGMAS, "draws_per_sigma": K, "spread_noises": M,
    "sensitivity_mean": S.mean(0).round(4).tolist(), "sensitivity_p10_p50_p90": np.percentile(S, [10, 50, 90], 0).round(4).tolist(),
    "sensitivity_max_over_min_frame": (S.max(0) / S.min(0)).round(1).tolist(),
    "spread_mean": round(float(spread.mean()), 5), "spread_p10_p90": np.percentile(spread, [10, 90]).round(5).tolist(),
    "spearman_sensitivity_vs_spread": [round(r, 3) for r in rho],
    "spearman_sensitivity_vs_sigma0.1": [round(r, 3) for r in rho_s_sig],
    "velocity_cosine_per_step_sigma0.01": vcos[:, 0].mean(0).round(6).tolist(),
    "velocity_cosine_per_step_sigma0.1": vcos[:, 2].mean(0).round(6).tolist(),
    "x0hat_diff_per_step_sigma0.01": x0d[:, 0].mean(0).round(5).tolist(),
    "x0hat_diff_per_step_sigma0.1": x0d[:, 2].mean(0).round(5).tolist(),
    "sensitivity_per_dim_sigma0.01": dict(zip(DIMS, S_dim[:, 0].mean(0).round(4).tolist())),
    "spread_per_dim": dict(zip(DIMS, spread_dim.mean(0).round(5).tolist())),
    "spearman_sensitivity_vs_episode_progress": round(spearman(S[:, 0], frac), 3),
    "top_sensitive_frames": [{**meta[i], "S": round(float(S[i, 0]), 3), "spread": round(float(spread[i]), 4)} for i in top],
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
np.savez(OUT / "noise_sensitivity.npz", S=S, S_dim=S_dim, vcos=vcos, x0d=x0d, spread=spread, spread_dim=spread_dim,
         episode=np.array([m["episode"] for m in meta]), step=np.array([m["step"] for m in meta]), frac=frac)

# ---- plots ----------------------------------------------------------------------------------------------------
INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"
SC = ["#80ccff", "#218bff", "#0a3069"]
def style(ax):
    ax.grid(True, color=GRID, lw=0.6); ax.tick_params(colors=INK2)
    for sp in ax.spines.values(): sp.set_color(GRID)
st = np.arange(1, STEPS + 1)
fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
ax = axes[0]
for j, sg in enumerate(SIGMAS):
    ax.plot(st, 1 - vcos[:, j].mean(0), "-o", color=SC[j], lw=2, ms=4, label=f"sigma={sg}")
ax.set_yscale("log"); ax.set_xticks(st); ax.set_xlabel("denoise step", color=INK2)
ax.set_title("velocity direction change: 1 - cos(v, v')", color=INK, fontsize=11); ax.legend(fontsize=8, frameon=False); style(ax)
ax = axes[1]
for j, sg in enumerate(SIGMAS):
    ax.plot(st, x0d[:, j].mean(0), "-o", color=SC[j], lw=2, ms=4, label=f"sigma={sg}")
ax.set_yscale("log"); ax.set_xticks(st); ax.set_xlabel("denoise step", color=INK2)
ax.set_title("predicted clean chunk change |x0hat - x0hat'|", color=INK, fontsize=11); ax.legend(fontsize=8, frameon=False); style(ax)
ax = axes[2]
ax.scatter(spread, S[:, 0], s=10, color="#0969da", alpha=0.6)
ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlabel("spread over 8 independent noises (multimodality proxy)", color=INK2)
ax.set_ylabel("sensitivity |da| / sigma  (sigma=0.01)", color=INK2)
ax.set_title(f"small-noise sensitivity vs spread (Spearman {rho[0]:.2f})", color=INK, fontsize=11); style(ax)
fig.suptitle(f"pi0.5 sensitivity to a tiny initial-noise perturbation, {F} LIBERO-10 frames", color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "sensitivity.png", dpi=150, facecolor="white"); plt.close(fig)

eps_ids = sorted(set(m["episode"] for m in meta))[:10]
fig, axes = plt.subplots(2, 5, figsize=(18, 6), sharey=True)
epi = np.array([m["episode"] for m in meta]); stp = np.array([m["step"] for m in meta])
for ax, e in zip(axes.flat, eps_ids):
    sel = np.where(epi == e)[0]
    o = sel[np.argsort(stp[sel])]
    ax.plot(stp[o], S[o, 0], "-o", color="#0969da", ms=3, lw=1.5, label="sensitivity")
    ax2 = ax.twinx(); ax2.plot(stp[o], spread[o], "-", color="#bf8700", lw=1.2, alpha=0.8); ax2.set_yticks([])
    ax.set_yscale("log"); ax.set_title(f"episode {e} (task {meta[o[0]]['task_id']})", fontsize=9, color=INK)
    ax.set_xlabel("env step", fontsize=8, color=INK2); style(ax)
axes[0, 0].set_ylabel("sensitivity (blue)\nspread (orange, own scale)", fontsize=8, color=INK2)
fig.tight_layout(); fig.savefig(OUT / "episodes.png", dpi=140, facecolor="white"); plt.close(fig)

fig, axes = plt.subplots(1, len(top), figsize=(3 * len(top), 3.4))
for ax, i in zip(axes, top):
    img = samples[i]["batch"]["observation.images.image"][0].float().permute(1, 2, 0).numpy()
    ax.imshow(np.clip(img if img.max() <= 1.5 else img / 255, 0, 1)); ax.axis("off")
    ax.set_title(f"ep {meta[i]['episode']} step {meta[i]['step']}\nS={S[i, 0]:.2f}", fontsize=9, color=INK)
fig.suptitle("most sensitive frames (sigma=0.01)", color=INK); fig.tight_layout()
fig.savefig(OUT / "top_frames.png", dpi=130, facecolor="white"); plt.close(fig)
print(json.dumps(summary, indent=1))
