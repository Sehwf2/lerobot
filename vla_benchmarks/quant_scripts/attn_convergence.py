"""T-GATE-style temporal analysis of attention in pi0.5's action expert (Zhang et al., arXiv 2404.02747, Sec. 4.1).

T-GATE: C_t = softmax(Q K^T / sqrt d) V of each cross-attention module at inference step t; report the L2 distance
||C_t - C_{t+1}|| averaged over inputs and depths per step (their Fig. 2), plus the mean predicted noise per step
(Fig. 3a). pi0.5 has no separate cross-attention: each expert layer runs one joint softmax of the 50 action-token
queries over [prefix keys (images + language, cached once) | the 50 action keys]. Per expert layer and Euler step:
  C_full  = A V                      (attention output before o_proj; T-GATE's C_t for a joint attention)
  C_cross = A[..., prefix] V_prefix  (part coming from image/language keys: the analogue of cross-attention)
  C_self  = A[..., action] V_action  (part coming from the action tokens themselves)
  A       = attention probabilities  (heads x 50 x keys)
  mass    = share of attention on image / language / action keys
Distances: raw L2 over the whole tensor (T-GATE) and relative ||dC|| / ||C_t||.
Inputs: recorded LIBERO-10 frames (eval_logs/quant13/rollouts_bf16.pt) x noise seeds, bf16, NFE 10.
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    uv run python vla_benchmarks/quant_scripts/attn_convergence.py [model] [n_seeds] [max_samples]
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
import transformers.models.gemma.modeling_gemma as mg

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy
from lerobot.policies.common.vla_utils import clone_past_key_values, make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
N_SEEDS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
MAX_SAMPLES = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
OUT = Path("eval_logs/attn_convergence")
OUT.mkdir(parents=True, exist_ok=True)
dev, STEPS = "cuda", 10

policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
H = cfg.chunk_size
expert_attn = {id(l.self_attn): i for i, l in enumerate(model.paligemma_with_expert.gemma_expert.model.layers)}
NL = len(expert_attn)

# ---- capture: wrap transformers' eager attention (library file untouched) -------------------------------------
STATE = {"on": False, "seg": None, "cur": {}}
_orig_eager = mg.eager_attention_forward


def _capture_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = expert_attn.get(id(module))
    if STATE["on"] and li is not None:
        v = mg.repeat_kv(value, module.num_key_value_groups).float()          # (1, H, keys, d)
        a = w.float()                                                          # (1, H, 50, keys)
        P = a.shape[-1] - H                                                    # prefix keys
        STATE["cur"][li] = {"A": a[0], "full": (a @ v)[0], "cross": (a[..., :P] @ v[:, :, :P])[0],
                            "self": (a[..., P:] @ v[:, :, P:])[0]}
    return out, w


mg.eager_attention_forward = _capture_eager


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
    n_img = len(images) * 256
    return pad, pkv, n_img


@torch.no_grad()
def velocity(pad, pkv, x, t):
    """Same computation as PI05Pytorch.denoise_step."""
    return model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x,
                              timestep=torch.full((1,), t, dtype=torch.float32, device=dev))


KINDS = ("full", "cross", "self", "A")
d_raw = {k: np.zeros((0, STEPS - 1, NL)) for k in KINDS}     # (input, step pair, layer)
d_rel = {k: np.zeros((0, STEPS - 1, NL)) for k in KINDS}
mass = np.zeros((0, STEPS, NL, 3))                           # image / language / action share
vmean = np.zeros((0, STEPS))
vabs = np.zeros((0, STEPS))

data = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)
samples = data["samples"][:MAX_SAMPLES]
t0 = time.time()
for si, smp in enumerate(samples):
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
    pad, pkv, n_img = prefix(batch)
    for seed in range(N_SEEDS):
        g = torch.Generator(device=dev).manual_seed(1000 * seed + si)
        x = torch.randn(1, H, cfg.max_action_dim, device=dev, generator=g)
        prev = None
        rr = {k: np.zeros((STEPS - 1, NL)) for k in KINDS}
        rl = {k: np.zeros((STEPS - 1, NL)) for k in KINDS}
        ms = np.zeros((STEPS, NL, 3))
        vm, va = np.zeros(STEPS), np.zeros(STEPS)
        for s in range(STEPS):
            STATE["on"], STATE["cur"] = True, {}
            v = velocity(pad, pkv, x, 1.0 - s / STEPS)
            STATE["on"] = False
            cur = STATE["cur"]
            assert len(cur) == NL, f"captured {len(cur)} expert layers, expected {NL}"
            for li in range(NL):
                A = cur[li]["A"]
                P = A.shape[-1] - H
                tot = A.sum(-1).mean()
                ms[s, li] = [float(A[..., :n_img].sum(-1).mean() / tot), float(A[..., n_img:P].sum(-1).mean() / tot),
                             float(A[..., P:].sum(-1).mean() / tot)]
                if prev is not None:
                    for k in KINDS:
                        diff = (cur[li][k] - prev[li][k]).norm()
                        rr[k][s - 1, li] = float(diff)
                        rl[k][s - 1, li] = float(diff / prev[li][k].norm().clamp_min(1e-12))
            prev = cur
            vm[s], va[s] = float(v[0, :, :7].mean()), float(v[0, :, :7].abs().mean())
            x = x - v / STEPS
        for k in KINDS:
            d_raw[k] = np.concatenate([d_raw[k], rr[k][None]])
            d_rel[k] = np.concatenate([d_rel[k], rl[k][None]])
        mass = np.concatenate([mass, ms[None]])
        vmean = np.concatenate([vmean, vm[None]])
        vabs = np.concatenate([vabs, va[None]])
    if si % 25 == 0:
        print(f"[{si + 1}/{len(samples)}] {time.time() - t0:.0f}s  rel d(cross) per step: "
              f"{np.round(d_rel['cross'].mean((0, 2)), 4).tolist()}", flush=True)

n = len(vmean)
np.savez(OUT / "attn_convergence.npz", **{f"raw_{k}": d_raw[k] for k in KINDS}, **{f"rel_{k}": d_rel[k] for k in KINDS},
         mass=mass, vmean=vmean, vabs=vabs)
summary = {
    "inputs": n, "frames": len(samples), "noise_seeds": N_SEEDS, "model": path, "steps": STEPS, "expert_layers": NL,
    "prefix_image_tokens": n_img, "step_pairs": [f"{s}->{s + 1}" for s in range(1, STEPS)],
    **{f"raw_L2_{k}_mean": d_raw[k].mean((0, 2)).round(5).tolist() for k in KINDS},
    **{f"raw_L2_{k}_std": d_raw[k].mean(2).std(0).round(5).tolist() for k in KINDS},
    **{f"rel_L2_{k}_mean": d_rel[k].mean((0, 2)).round(5).tolist() for k in KINDS},
    "mass_image_per_step": mass[..., 0].mean((0, 2)).round(4).tolist(),
    "mass_language_per_step": mass[..., 1].mean((0, 2)).round(4).tolist(),
    "mass_action_per_step": mass[..., 2].mean((0, 2)).round(4).tolist(),
    "mean_velocity_per_step": vmean.mean(0).round(5).tolist(), "mean_abs_velocity_per_step": vabs.mean(0).round(5).tolist(),
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)

# ---- plots ----------------------------------------------------------------------------------------------------
INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"
C3 = {"cross": "#0969da", "self": "#bf8700", "full": "#1f2328", "A": "#8250df"}
LBL = {"cross": "cross part (action -> image/lang)", "self": "self part (action -> action)",
       "full": "full attention output A·V", "A": "attention map A"}
xs = np.arange(1, STEPS)

def style(ax):
    ax.grid(True, color=GRID, lw=0.6); ax.tick_params(colors=INK2)
    for sp in ax.spines.values(): sp.set_color(GRID)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
ax = axes[0]                                                   # T-GATE Fig. 2 analogue (raw L2, mean +- std)
for k in ("cross", "self", "full"):
    m, sd = d_raw[k].mean((0, 2)), d_raw[k].mean(2).std(0)
    ax.plot(xs, m, "-o", color=C3[k], lw=2, ms=4, label=LBL[k]); ax.fill_between(xs, m - sd, m + sd, color=C3[k], alpha=0.15)
ax.set_title("||C_t - C_t+1||  (L2, mean over inputs & layers)", color=INK, fontsize=11)
ax.set_xlabel("denoise step t  (pair t -> t+1)", color=INK2); ax.set_xticks(xs); ax.legend(fontsize=8, frameon=False); style(ax)
ax = axes[1]                                                   # relative change
for k in ("cross", "self", "full", "A"):
    ax.plot(xs, d_rel[k].mean((0, 2)), "-o", color=C3[k], lw=2, ms=4, label=LBL[k])
ax.set_yscale("log"); ax.set_title("relative change ||C_t - C_t+1|| / ||C_t||", color=INK, fontsize=11)
ax.set_xlabel("denoise step t", color=INK2); ax.set_xticks(xs); ax.legend(fontsize=8, frameon=False); style(ax)
ax = axes[2]                                                   # attention mass per step
for j, (nm, c) in enumerate([("image", "#0969da"), ("language", "#1a7f37"), ("action", "#bf8700")]):
    ax.plot(np.arange(1, STEPS + 1), mass[..., j].mean((0, 2)), "-o", color=c, lw=2, ms=4, label=f"{nm} keys")
ax.set_title("share of attention on each key type", color=INK, fontsize=11)
ax.set_xlabel("denoise step", color=INK2); ax.set_xticks(np.arange(1, STEPS + 1)); ax.set_ylim(0, 1); ax.legend(fontsize=8, frameon=False); style(ax)
fig.suptitle(f"pi0.5 action-expert attention over denoising (T-GATE Sec. 4.1 method), {n} inputs = {len(samples)} LIBERO-10 frames x {N_SEEDS} noise seeds",
             color=INK, fontsize=12)
fig.tight_layout(); fig.savefig(OUT / "convergence.png", dpi=150, facecolor="white"); plt.close(fig)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))              # per-layer heatmaps
for ax, k in zip(axes, ("cross", "self", "A")):
    im = ax.imshow(d_rel[k].mean(0).T, aspect="auto", cmap="Blues", origin="lower",
                   extent=(0.5, STEPS - 0.5, -0.5, NL - 0.5))
    ax.set_title(f"relative change per layer: {LBL[k]}", color=INK, fontsize=10)
    ax.set_xlabel("denoise step t (t -> t+1)", color=INK2); ax.set_ylabel("expert layer", color=INK2); ax.set_xticks(xs)
    fig.colorbar(im, ax=ax, fraction=0.04)
fig.tight_layout(); fig.savefig(OUT / "per_layer.png", dpi=150, facecolor="white"); plt.close(fig)

fig, axes = plt.subplots(1, 2, figsize=(11, 4))                # T-GATE Fig. 3a analogue + per-layer mass
ax = axes[0]
ax.plot(np.arange(1, STEPS + 1), vmean.mean(0), "-o", color=INK, lw=2, ms=4, label="mean of predicted velocity")
ax.plot(np.arange(1, STEPS + 1), vabs.mean(0), "-o", color="#0969da", lw=2, ms=4, label="mean |predicted velocity|")
ax.set_title("predicted velocity per step (T-GATE Fig. 3a analogue)", color=INK, fontsize=10)
ax.set_xlabel("denoise step", color=INK2); ax.set_xticks(np.arange(1, STEPS + 1)); ax.legend(fontsize=8, frameon=False); style(ax)
ax = axes[1]
w = 0.27
lay = np.arange(NL)
for j, (nm, c) in enumerate([("image", "#0969da"), ("language", "#1a7f37"), ("action", "#bf8700")]):
    ax.bar(lay + (j - 1) * w, mass[..., j].mean((0, 1)), width=w, color=c, label=nm)
ax.set_title("attention share per expert layer (all steps)", color=INK, fontsize=10)
ax.set_xlabel("expert layer", color=INK2); ax.legend(fontsize=8, frameon=False); style(ax)
fig.tight_layout(); fig.savefig(OUT / "velocity_and_mass.png", dpi=150, facecolor="white"); plt.close(fig)
print(json.dumps(summary, indent=1))
print("saved", OUT)
