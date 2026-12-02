"""Attention entropy of pi0.5's VLM (PaliGemma's Gemma LLM) over the prefix, per layer x head, for the same 347
LIBERO frames as attn_entropy_tokens.py (action expert). Companion to entropy_layer_head.png.

The prefix (3 camera slots x 256 image tokens + language tokens incl. the state text) is processed once per inference
with a fully bidirectional mask over the valid (non-padded) tokens. For every VLM layer / head / valid query token:
normalized entropy = -sum p log p / log(#valid keys) (0 = one key, 1 = uniform), plus the attention mass that the
query puts on image keys. Query groups: image tokens of each valid camera slot, and language tokens.
Output eval_logs/vlm_attn_entropy/: vlm_entropy.npz (per frame: entropy and image-mass (L, H, groups); per layer and
query position: mean entropy), vlm_entropy_layer_head.png, vlm_entropy_layers.png, summary.json
usage (idle GPU, or cpu with a frame limit): CUDA_VISIBLE_DEVICES=<g> uv run python \
    vla_benchmarks/quant_scripts/vlm_attn_entropy.py [cuda|cpu] [max_frames] [model]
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

dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
max_frames = int(sys.argv[2]) if len(sys.argv) > 2 else 10**9
path = sys.argv[3] if len(sys.argv) > 3 else "./vla_models/pi05_libero_finetuned"
OUT = Path("eval_logs/vlm_attn_entropy")
OUT.mkdir(parents=True, exist_ok=True)
cfg = PreTrainedConfig.from_pretrained(path)
cfg.pretrained_path = Path(path)
cfg.device = dev
policy = make_policy(cfg=cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model = policy.model
lm = model.paligemma_with_expert.paligemma.model.language_model
LAYER = {id(l.self_attn): i for i, l in enumerate(lm.layers)}
L, NH = len(lm.layers), lm.config.num_attention_heads
samples = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)["samples"][:max_frames]
CUR = {}
_orig = mg.eager_attention_forward


def capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = LAYER.get(id(module))
    if li is not None and "valid" in CUR:
        v = CUR["valid"]
        p = w[0][:, v][:, :, v].float()                                   # (H, Q, K) over valid tokens
        ent = -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(len(v))   # (H, Q)
        img_mass = p[:, :, CUR["img_k"]].sum(-1)                           # (H, Q)
        CUR["ent"][li] = ent.cpu()
        CUR["img"][li] = img_mass.cpu()
    return out, w


mg.eager_attention_forward = capture
ENT, IMG, GROUPS = [], [], None
pos_sum, pos_n = None, 0
t0 = time.time()
with torch.no_grad():
    for f, smp in enumerate(samples):
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
        images, img_masks = policy._preprocess_images(batch)
        states, state_masks = policy._prepare_memory_states(batch)
        embs, pad, att = model.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                                            batch[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks)
        P, n_img = pad.shape[1], len(images)
        per = (P - batch[OBS_LANGUAGE_TOKENS].shape[1]) // n_img            # image tokens per camera slot
        valid = torch.nonzero(pad[0]).squeeze(1).cpu()
        group_of = np.full(P, -1)
        for c in range(n_img):
            group_of[c * per:(c + 1) * per] = c
        group_of[n_img * per:] = n_img                                     # language (incl. state text)
        gv = group_of[valid.numpy()]
        if GROUPS is None:
            names = [f"image cam{c}" for c in range(n_img)] + ["language"]
            GROUPS = names
            pos_sum = np.zeros((L, P))
            pos_cnt = np.zeros(P)
        CUR.update(valid=valid.to(dev), img_k=torch.tensor(np.nonzero(gv < n_img)[0], device=dev),
                   ent=[None] * L, img=[None] * L)
        lm.config._attn_implementation = "eager"
        lm.forward(inputs_embeds=embs, attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                   position_ids=torch.cumsum(pad, dim=1) - 1, use_cache=False)
        e = torch.stack(CUR["ent"]).numpy()                                # (L, H, Qvalid)
        im = torch.stack(CUR["img"]).numpy()
        ge = np.full((L, NH, len(GROUPS)), np.nan, np.float32)
        gi = np.full((L, NH, len(GROUPS)), np.nan, np.float32)
        for g in range(len(GROUPS)):
            sel = gv == g
            if sel.any():
                ge[:, :, g], gi[:, :, g] = e[:, :, sel].mean(-1), im[:, :, sel].mean(-1)
        ENT.append(ge)
        IMG.append(gi)
        pos_sum[:, valid.numpy()] += e.mean(1)
        pos_cnt[valid.numpy()] += 1
        if f % 50 == 0:
            print(f"[{f + 1}/{len(samples)}] {time.time() - t0:.0f}s valid={len(valid)} groups={GROUPS}", flush=True)
ENT, IMG = np.stack(ENT), np.stack(IMG)                                    # (F, L, H, G)
pos_mean = pos_sum / np.maximum(pos_cnt, 1)
np.savez(OUT / "vlm_entropy.npz", entropy=ENT, image_mass=IMG, groups=np.array(GROUPS), pos_mean=pos_mean,
         pos_count=pos_cnt)

# ---- figures
INK, INK2 = "#1f2328", "#57606a"
present = [g for g in range(len(GROUPS)) if not np.isnan(ENT[:, :, :, g]).all()]
img_groups = [g for g in present if GROUPS[g].startswith("image")]
panels = [("image tokens (valid cameras)", np.nanmean(ENT[:, :, :, img_groups], axis=(0, 3))),
          ("language tokens", np.nanmean(ENT[:, :, :, -1], axis=0))]
vmin = min(np.nanmin(m) for _, m in panels)
vmax = max(np.nanmax(m) for _, m in panels)
fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True)
for ax, (title, M) in zip(axes, panels):
    im = ax.imshow(M, origin="lower", aspect="auto", cmap="Blues", vmin=vmin, vmax=vmax)
    for li in range(L):
        for h in range(NH):
            ax.text(h, li, f"{M[li, h]:.2f}", ha="center", va="center", fontsize=6.5,
                    color="white" if (M[li, h] - vmin) / (vmax - vmin) > 0.55 else INK)
    ax.set_title(f"queries: {title}", fontsize=10, color=INK)
    ax.set_xlabel("head", color=INK2)
    ax.set_xticks(range(NH)); ax.set_yticks(range(L)); ax.tick_params(labelsize=7, colors=INK2)
axes[0].set_ylabel("VLM (Gemma) layer", color=INK2)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.set_label("normalized attention entropy (darker = more diffuse)", color=INK2)
fig.suptitle(f"pi0.5 VLM prefix: attention entropy per layer x head\n(mean over {len(ENT)} LIBERO frames; keys = all "
             "valid prefix tokens; 0 = one key, 1 = uniform)", color=INK, fontsize=11)
fig.savefig(OUT / "vlm_entropy_layer_head.png", dpi=150, facecolor="white", bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
colors = ["#0969da", "#bf8700", "#8250df", "#1a7f37"]
for g, c in zip(present, colors):
    axes[0].plot(np.nanmean(ENT[:, :, :, g], axis=(0, 2)), "-o", ms=3, lw=2, color=c, label=GROUPS[g])
    axes[1].plot(np.nanmean(IMG[:, :, :, g], axis=(0, 2)), "-o", ms=3, lw=2, color=c, label=GROUPS[g])
axes[0].set_title("entropy by layer (mean over heads)", color=INK, fontsize=10)
axes[1].set_title("attention mass on image keys by layer (mean over heads)", color=INK, fontsize=10)
for ax in axes:
    ax.set_xlabel("VLM layer", color=INK2); ax.grid(True, color="#d0d7de", lw=0.6); ax.legend(fontsize=8, frameon=False)
axes[0].set_ylabel("normalized entropy", color=INK2)
axes[1].set_ylabel("fraction of attention", color=INK2)
fig.tight_layout()
fig.savefig(OUT / "vlm_entropy_layers.png", dpi=150, facecolor="white")
plt.close(fig)

summary = {"frames": int(len(ENT)), "groups": GROUPS, "valid_groups": [GROUPS[g] for g in present],
           "layer_mean_entropy": {GROUPS[g]: np.round(np.nanmean(ENT[:, :, :, g], axis=(0, 2)), 3).tolist() for g in present},
           "layer_image_mass": {GROUPS[g]: np.round(np.nanmean(IMG[:, :, :, g], axis=(0, 2)), 3).tolist() for g in present}}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
