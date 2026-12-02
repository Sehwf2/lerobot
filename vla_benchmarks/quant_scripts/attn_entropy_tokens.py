"""Per-query-token attention entropy in pi0.5's action expert vs per-token uncertainty (follow-up to attn_entropy.py).

Per frame: base noise (generator seed = frame index, as in noise_sensitivity.py / attn_entropy.py) run once with
eager attention captured -> normalized entropy of every (step, layer, head, action-token query); plus M-1 more
independent noises -> per-token spread = mean pairwise |a_i - a_j| over the 7 action dims, for all 50 chunk
positions (token 0 = next action, 49 = furthest; LIBERO executes tokens 0-9).
Analyses: entropy vs token position; spread vs position; within-frame Spearman over the 50 tokens (does the most
diffuse query belong to the most uncertain action?) per (layer, head); across-frame Spearman using only the
executed tokens 0-9 (vs attn_entropy.py, which averaged all 50 queries).
usage (idle GPU only; aborts otherwise): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    uv run python vla_benchmarks/quant_scripts/attn_entropy_tokens.py [model]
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
OUT = Path("eval_logs/attn_entropy_tokens")
OUT.mkdir(parents=True, exist_ok=True)
dev, STEPS, M, NEXEC = "cuda", 10, 8, 10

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


def _capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = expert_attn.get(id(module))
    if STATE["on"] and li is not None:
        p = w[0].float()                                          # (heads, 50 queries, keys); masked keys are 0
        h = -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(STATE["valid"] + H)
        STATE["rec"][li] = h                                      # (heads, 50)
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


@torch.no_grad()
def run(pad, pkv, x, capture):
    ents = []
    for s in range(STEPS):
        STATE["on"], STATE["rec"] = capture, {}
        v = model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x,
                               timestep=torch.full((1,), 1.0 - s / STEPS, dtype=torch.float32, device=dev))
        STATE["on"] = False
        if capture:
            ents.append(torch.stack([STATE["rec"][l] for l in range(NL)]))   # (layers, heads, 50)
        x = x - v / STEPS
    return x[0, :, :7].float(), (torch.stack(ents) if capture else None)


data = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)
samples = data["samples"]
F = len(samples)
E = np.zeros((F, STEPS, NL, NH, H), dtype=np.float16)
SP = np.zeros((F, H), dtype=np.float32)                          # per-token spread
t0 = time.time()
for i, smp in enumerate(samples):
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
    pad, pkv = prefix(batch)
    STATE["valid"] = int(pad.sum())
    g = torch.Generator(device=dev).manual_seed(i)
    a0, ent = run(pad, pkv, torch.randn(1, H, AD, device=dev, generator=g), True)
    E[i] = ent.cpu().numpy().astype(np.float16)
    finals = [a0] + [run(pad, pkv, torch.randn(1, H, AD, device=dev, generator=g), False)[0] for _ in range(M - 1)]
    A = torch.stack(finals)                                         # (M, 50, 7)
    iu = torch.triu_indices(M, M, 1)
    SP[i] = (A[iu[0]] - A[iu[1]]).abs().mean((0, 2)).cpu().numpy()  # (50,)
    if i % 50 == 0:
        print(f"[{i + 1}/{F}] {time.time() - t0:.0f}s", flush=True)
np.save(OUT / "entropy_tokens.npy", E)
np.save(OUT / "spread_tokens.npy", SP)


def rank(a, axis=-1):
    return np.argsort(np.argsort(a, axis=axis, kind="stable"), axis=axis, kind="stable").astype(np.float64)


def spearman(a, b):
    return float(np.corrcoef(rank(a), rank(b))[0, 1])


def spearman_rows(a, b):
    """row-wise Spearman of (n, k) arrays -> (n,)"""
    ra, rb = rank(a), rank(b)
    ra -= ra.mean(1, keepdims=True); rb -= rb.mean(1, keepdims=True)
    return (ra * rb).sum(1) / np.sqrt((ra ** 2).sum(1) * (rb ** 2).sum(1))


Ef = E.astype(np.float32).mean(1)                                   # mean over steps -> (F, layer, head, token)
ent_pos_layer = Ef.mean((0, 2))                                    # (layer, token)
ent_pos_all = Ef.mean((0, 1, 2))                                   # (token,)
spread_pos = SP.mean(0)
# within-frame: across the 50 tokens of one frame, entropy (layer, head) vs per-token spread
within = np.array([[spearman_rows(Ef[:, l, h], SP).mean() for h in range(NH)] for l in range(NL)])
within_layer = np.array([spearman_rows(Ef[:, l].mean(1), SP).mean() for l in range(NL)])
# within-frame after removing the common position trend (residuals vs the mean profile over frames)
Er, Sr = Ef - Ef.mean(0, keepdims=True), SP - SP.mean(0, keepdims=True)
within_resid = np.array([[spearman_rows(Er[:, l, h], Sr).mean() for h in range(NH)] for l in range(NL)])
# across frames: executed tokens 0..9 only vs all 50 (attn_entropy.py used all 50)
sp_exec = SP[:, :NEXEC].mean(1)
across_exec = np.array([[spearman(Ef[:, l, h, :NEXEC].mean(1), sp_exec) for h in range(NH)] for l in range(NL)])
across_all = np.array([[spearman(Ef[:, l, h].mean(1), sp_exec) for h in range(NH)] for l in range(NL)])
ep = np.array([s["episode"] for s in samples]); A_, B_ = ep % 2 == 0, ep % 2 == 1
half = lambda Xa, Xb: float(np.corrcoef(Xa.ravel(), Xb.ravel())[0, 1])
wa = np.array([[spearman_rows(Er[A_, l, h], Sr[A_]).mean() for h in range(NH)] for l in range(NL)])
wb = np.array([[spearman_rows(Er[B_, l, h], Sr[B_]).mean() for h in range(NH)] for l in range(NL)])


def top(Mx, k=5):
    o = np.argsort(-np.abs(Mx).ravel())[:k]
    return [(int(j // NH), int(j % NH), round(float(Mx.ravel()[j]), 3)) for j in o]


summary = {
    "frames": F, "tokens": H, "executed_tokens": NEXEC, "noises_for_spread": M,
    "entropy_by_token_all_layers": ent_pos_all.round(4).tolist(),
    "entropy_exec_vs_rest_per_layer": [[round(float(ent_pos_layer[l, :NEXEC].mean()), 3), round(float(ent_pos_layer[l, NEXEC:].mean()), 3)]
                                       for l in range(NL)],
    "spread_by_token": spread_pos.round(4).tolist(),
    "spread_exec_vs_rest": [round(float(spread_pos[:NEXEC].mean()), 4), round(float(spread_pos[NEXEC:].mean()), 4)],
    "within_frame_rho_layer_mean_entropy": within_layer.round(3).tolist(),
    "within_frame_rho_strongest(layer,head,rho)": top(within),
    "within_frame_rho_position_removed_strongest": top(within_resid),
    "within_frame_rho_position_removed_split_half_consistency": round(half(wa, wb), 3),
    "across_frame_exec_tokens_strongest": top(across_exec),
    "across_frame_all_tokens_strongest": top(across_all),
    "across_frame_exec_vs_all_mean_abs_rho": [round(float(np.abs(across_exec).mean()), 3), round(float(np.abs(across_all).mean()), 3)],
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
np.savez(OUT / "token_rhos.npz", within=within, within_resid=within_resid, across_exec=across_exec, across_all=across_all)

INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"
def style(ax):
    ax.grid(True, color=GRID, lw=.6); ax.tick_params(colors=INK2)
    for s_ in ax.spines.values(): s_.set_color(GRID)
fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
ax = axes[0]
im = ax.imshow(ent_pos_layer, aspect="auto", cmap="Blues", origin="lower")
ax.axvline(NEXEC - 0.5, color="#cf222e", lw=1.2, ls="--")
ax.set_xlabel("action token (query) position   | red: executed tokens 0-9 on the left", color=INK2)
ax.set_ylabel("expert layer", color=INK2); ax.set_title("entropy by query position (mean over heads, steps, frames)", color=INK, fontsize=10)
fig.colorbar(im, ax=ax, fraction=.04)
ax = axes[1]
ax.plot(range(H), spread_pos, color="#bf8700", lw=2, label="spread (uncertainty)")
ax.axvspan(-0.5, NEXEC - 0.5, color="#cf222e", alpha=.07)
ax2 = ax.twinx(); ax2.plot(range(H), ent_pos_all, color="#0969da", lw=2, label="entropy (all layers/heads)"); ax2.tick_params(colors=INK2)
ax.set_xlabel("action token position (shaded: executed)", color=INK2); ax.set_ylabel("spread", color="#bf8700"); ax2.set_ylabel("entropy", color="#0969da")
ax.set_title("uncertainty and entropy along the chunk", color=INK, fontsize=10); style(ax)
ax = axes[2]
im = ax.imshow(within_resid, aspect="auto", cmap="RdBu_r", origin="lower", vmin=-.3, vmax=.3)
ax.set_xlabel("head", color=INK2); ax.set_ylabel("expert layer", color=INK2); ax.set_xticks(range(NH))
ax.set_title("within-frame Spearman over 50 tokens (position trend removed)\nred: more diffuse query -> more uncertain action", color=INK, fontsize=10)
fig.colorbar(im, ax=ax, fraction=.04)
fig.tight_layout(); fig.savefig(OUT / "tokens.png", dpi=150, facecolor="white"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for ax, Mx, ttl in ((axes[0], across_exec, "across frames, executed tokens 0-9"), (axes[1], across_all, "across frames, all 50 tokens")):
    im = ax.imshow(Mx, aspect="auto", cmap="RdBu_r", origin="lower", vmin=-.6, vmax=.6)
    for l in range(NL):
        for h in range(NH):
            ax.text(h, l, f"{Mx[l, h]:.2f}", ha="center", va="center", fontsize=6, color="white" if abs(Mx[l, h]) > .4 else INK)
    ax.set_xticks(range(NH)); ax.set_xlabel("head", color=INK2); ax.set_ylabel("expert layer", color=INK2)
    ax.set_title(f"Spearman entropy vs spread of tokens 0-9 ({ttl})", color=INK, fontsize=9); fig.colorbar(im, ax=ax, fraction=.046)
fig.tight_layout(); fig.savefig(OUT / "across_frames.png", dpi=150, facecolor="white"); plt.close(fig)
print(json.dumps(summary, indent=1))
