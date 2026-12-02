"""Per-head Shannon entropy of pi0.5 action-expert attention, and whether it tracks the policy's uncertainty.

For every recorded LIBERO frame (same base noise as noise_sensitivity.py: torch generator seed = frame index) the
unmodified 10-step Euler loop is run once; transformers' eager attention is wrapped (library file untouched) to read
the 8 query heads x 50 action queries x keys probabilities of each of the 18 expert layers at each step:
  H_norm = -sum p log p / log(#valid keys)   (masked keys excluded; 0 = one key, 1 = uniform), mean over queries
  H_prefix / H_action: entropy of the renormalized distribution inside prefix keys / inside the 50 action keys
  action_mass: share of the head's attention on action keys
Uncertainty per frame comes from eval_logs/noise_sensitivity (spread over 8 independent noises; sensitivity at
sigma = 0.1). Spearman correlation per (layer, head) and per layer tells whether high entropy means reliable
(negative rho) or unreliable (positive rho).
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    uv run python vla_benchmarks/quant_scripts/attn_entropy.py [model]
"""

import json
import math
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
OUT = Path("eval_logs/attn_entropy")
OUT.mkdir(parents=True, exist_ok=True)
dev, STEPS = "cuda", 10
UNC = np.load("eval_logs/noise_sensitivity/noise_sensitivity.npz")

policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
H, AD = cfg.chunk_size, cfg.max_action_dim
layers = model.paligemma_with_expert.gemma_expert.model.layers
expert_attn = {id(l.self_attn): i for i, l in enumerate(layers)}
NL, NH = len(layers), layers[0].self_attn.config.num_attention_heads

STATE = {"on": False, "valid": None, "rec": {}}
_orig_eager = mg.eager_attention_forward


def _ent(p, valid):
    """normalized entropy over the last dim; p already 0 on masked keys; valid = number of valid keys."""
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-12)
    h = -(p * torch.log(p.clamp_min(1e-30))).sum(-1)
    return h / math.log(max(valid, 2))


def _capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = expert_attn.get(id(module))
    if STATE["on"] and li is not None:
        p = w[0].float()                                          # (heads, 50, keys)
        P = p.shape[-1] - H
        vp = STATE["valid"]                                       # valid prefix keys
        STATE["rec"][li] = torch.stack([
            _ent(p, vp + H).mean(-1),                             # full
            _ent(p[..., :P], vp).mean(-1),                        # within prefix keys
            _ent(p[..., P:], H).mean(-1),                         # within action keys
            p[..., P:].sum(-1).mean(-1),                          # action mass
        ])                                                        # (4, heads)
    return out, w


mg.eager_attention_forward = _capture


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


data = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)
samples = data["samples"]
F = len(samples)
assert F == len(UNC["spread"]), "frame order must match noise_sensitivity.py (stride 1)"
E = np.zeros((F, STEPS, NL, 4, NH), dtype=np.float32)       # (frame, step, layer, kind, head)
t0 = time.time()
for i, smp in enumerate(samples):
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
    pad, pkv = prefix(batch)
    STATE["valid"] = int(pad.sum())
    g = torch.Generator(device=dev).manual_seed(i)            # same base noise as noise_sensitivity.py
    x = torch.randn(1, H, AD, device=dev, generator=g)
    with torch.no_grad():
        for s in range(STEPS):
            STATE["on"], STATE["rec"] = True, {}
            v = model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x,
                                   timestep=torch.full((1,), 1.0 - s / STEPS, dtype=torch.float32, device=dev))
            STATE["on"] = False
            E[i, s] = torch.stack([STATE["rec"][l] for l in range(NL)]).cpu().numpy()
            x = x - v / STEPS
    if i % 50 == 0:
        print(f"[{i + 1}/{F}] {time.time() - t0:.0f}s", flush=True)
np.save(OUT / "entropy.npy", E)


def rank(a):
    return np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


spread, sens = UNC["spread"], UNC["S"][:, 2]
Hfull = E[:, :, :, 0]                                         # (F, step, layer, head)
Hf = Hfull.mean(1)                                            # mean over steps -> (F, layer, head)
mass = E[:, :, :, 3].mean(1)
rho_head = np.array([[spearman(Hf[:, l, h], spread) for h in range(NH)] for l in range(NL)])
rho_head_s = np.array([[spearman(Hf[:, l, h], sens) for h in range(NH)] for l in range(NL)])
rho_layer = np.array([spearman(Hf[:, l].mean(1), spread) for l in range(NL)])
rho_step = np.array([spearman(Hfull[:, s].mean((1, 2)), spread) for s in range(STEPS)])
rho_all = spearman(Hf.mean((1, 2)), spread)
# split-half reliability of the per-head correlations (frames from odd vs even episodes) to separate signal from noise
ep = np.array([s["episode"] for s in samples])
A, B = ep % 2 == 0, ep % 2 == 1
rA = np.array([[spearman(Hf[A, l, h], spread[A]) for h in range(NH)] for l in range(NL)])
rB = np.array([[spearman(Hf[B, l, h], spread[B]) for h in range(NH)] for l in range(NL)])
split_consistency = float(np.corrcoef(rA.ravel(), rB.ravel())[0, 1])
order = np.argsort(rho_head.ravel())
best_neg = [(int(k // NH), int(k % NH), round(float(rho_head.ravel()[k]), 3)) for k in order[:5]]
best_pos = [(int(k // NH), int(k % NH), round(float(rho_head.ravel()[k]), 3)) for k in order[::-1][:5]]
lh = best_neg[0][:2] if abs(best_neg[0][2]) >= abs(best_pos[0][2]) else best_pos[0][:2]
q = np.quantile(Hf[:, lh[0], lh[1]], [0, .25, .5, .75, 1])
grp = [float(spread[(Hf[:, lh[0], lh[1]] >= q[k]) & (Hf[:, lh[0], lh[1]] <= q[k + 1])].mean()) for k in range(4)]
summary = {
    "frames": F, "layers": NL, "heads": NH, "valid_keys_example": STATE["valid"] + H,
    "entropy_mean_per_layer": Hf.mean((0, 2)).round(3).tolist(),
    "entropy_per_layer_head": Hf.mean(0).round(3).tolist(),
    "entropy_head_range_within_layer": (Hf.mean(0).max(1) - Hf.mean(0).min(1)).round(3).tolist(),
    "action_mass_per_layer_head": mass.mean(0).round(3).tolist(),
    "action_mass_head_range_within_layer": (mass.mean(0).max(1) - mass.mean(0).min(1)).round(3).tolist(),
    "entropy_mean_per_step": Hfull.mean((0, 2, 3)).round(4).tolist(),
    "spearman_all_mean_entropy_vs_spread": round(rho_all, 3),
    "spearman_layer_mean_entropy_vs_spread": rho_layer.round(3).tolist(),
    "spearman_step_mean_entropy_vs_spread": rho_step.round(3).tolist(),
    "spearman_head_vs_spread": rho_head.round(3).tolist(),
    "spearman_head_vs_sensitivity": rho_head_s.round(3).tolist(),
    "most_negative_heads(layer,head,rho)": best_neg, "most_positive_heads(layer,head,rho)": best_pos,
    "split_half_consistency_of_head_rhos": round(split_consistency, 3),
    "strongest_head": list(lh), "spread_by_entropy_quartile_of_strongest_head": [round(x, 4) for x in grp],
    "note": "|rho| > 0.105 is p < 0.05 for n = 347 if frames were independent; frames come from 19 episodes.",
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)

INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"
fig, axes = plt.subplots(1, 3, figsize=(17, 5.6))
for ax, M, ttl, cm, kw in ((axes[0], Hf.mean(0), "normalized attention entropy (mean over frames, steps)", "Blues", {}),
                           (axes[1], mass.mean(0), "share of attention on action tokens", "Oranges", {"vmin": 0, "vmax": 1}),
                           (axes[2], rho_head, "Spearman: head entropy vs uncertainty (spread)", "RdBu_r", {"vmin": -.6, "vmax": .6})):
    im = ax.imshow(M, aspect="auto", cmap=cm, origin="lower", **kw)
    for l in range(NL):
        for h in range(NH):
            ax.text(h, l, f"{M[l, h]:.2f}", ha="center", va="center", fontsize=6,
                    color="white" if (cm != "RdBu_r" and M[l, h] > (np.nanmax(M) * .6)) or abs(M[l, h]) > .4 else INK)
    ax.set_xticks(range(NH)); ax.set_yticks(range(NL)); ax.set_xlabel("head", color=INK2); ax.set_ylabel("expert layer", color=INK2)
    ax.set_title(ttl, color=INK, fontsize=10); fig.colorbar(im, ax=ax, fraction=0.046)
fig.suptitle(f"pi0.5 action-expert attention per head, {F} LIBERO-10 frames x 10 steps  (red = high entropy goes with high uncertainty)",
             color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "heads.png", dpi=150, facecolor="white"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
ax = axes[0]
cmap = plt.get_cmap("viridis")
for l in range(NL):
    ax.plot(range(1, STEPS + 1), Hfull[:, :, l].mean((0, 2)), color=cmap(l / (NL - 1)), lw=1.4)
ax.set_xlabel("denoise step", color=INK2); ax.set_ylabel("normalized entropy", color=INK2)
ax.set_title("entropy per layer over denoising (dark = layer 0, yellow = 17)", color=INK, fontsize=10); ax.grid(True, color=GRID, lw=.6)
ax = axes[1]
ax.bar(range(NL), rho_layer, color=["#cf222e" if r > 0 else "#0969da" for r in rho_layer])
ax.axhline(0.105, color=INK2, ls=":", lw=1); ax.axhline(-0.105, color=INK2, ls=":", lw=1)
ax.set_xlabel("expert layer", color=INK2); ax.set_ylabel("Spearman rho with spread", color=INK2)
ax.set_title("layer-mean entropy vs uncertainty (dotted: naive p=0.05)", color=INK, fontsize=10); ax.grid(True, axis="y", color=GRID, lw=.6)
ax = axes[2]
ax.bar(["Q1 low H", "Q2", "Q3", "Q4 high H"], grp, color=["#80ccff", "#54aeff", "#218bff", "#0a3069"])
ax.set_ylabel("mean spread (uncertainty)", color=INK2)
ax.set_title(f"frames by entropy of strongest head L{lh[0]} h{lh[1]} (rho {rho_head[lh[0], lh[1]]:.2f})", color=INK, fontsize=10)
ax.grid(True, axis="y", color=GRID, lw=.6)
fig.tight_layout(); fig.savefig(OUT / "layers_and_quartiles.png", dpi=150, facecolor="white"); plt.close(fig)
print(json.dumps({k: v for k, v in summary.items() if "per_layer_head" not in k and k != "spearman_head_vs_spread"
                  and k != "spearman_head_vs_sensitivity"}, indent=1))
