"""How pi0.5's action chunk evolves over the 10 flow-matching (Euler) denoising steps, on recorded LIBERO frames.

Flow-matching convention in lerobot pi0.5: t goes 1 (noise) -> 0 (action), x_t = t*noise + (1-t)*action, the expert
predicts velocity v = noise - action, Euler update x <- x - 0.1*v. At every step s we record
  x_s      current noisy chunk (input of step s)
  v_s      predicted velocity ("arrow"): direction the chunk is pushed; -t_s*v_s points from x_s to x0hat_s
  x0hat_s  = x_s - t_s*v_s, the clean chunk the model predicts at that step (what it would output if it stopped)
for the first 7 dims of all 50 action tokens. Actions are un-normalized with the policy's postprocessor.

Outputs (eval_logs/denoise_viz/): per observation
  <tag>_path.png   2x5 small multiples, one per step: end-effector path (cumulative dx,dy of the chunk, top view)
                   of x_s (gray) and x0hat_s (blue), arrows x_s -> x0hat_s every 5th token, final chunk dashed
  <tag>_dims.png   7 action dims vs token index: x0hat_s for every step (light = early, dark = late), final black
  <tag>_path.gif   the path panel animated over steps
  denoise_viz.json per-step distance of x0hat_s and x_s to the final chunk, and |v_s|
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
       python vla_benchmarks/quant_scripts/denoise_viz.py [./vla_models/pi05_libero_finetuned] [seed]
"""

import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.policies.common.vla_utils import clone_past_key_values, make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0
ROLL = "eval_logs/quant13/rollouts_bf16.pt"
OUT = Path("eval_logs/denoise_viz")
OUT.mkdir(parents=True, exist_ok=True)
dev, STEPS, FULL, ADIM = "cuda", 10, 50, 7
NAMES = ["dx", "dy", "dz", "droll", "dpitch", "dyaw", "gripper"]
INK, INK2, MUTED, GRID, BLUE = "#1f2328", "#57606a", "#8c959f", "#d0d7de", "#0969da"
RAMP = plt.get_cmap("Blues")(np.linspace(0.25, 1.0, STEPS))   # one hue: light = early step, dark = late

policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
_, post = make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=policy_cfg.pretrained_path,
                                   preprocessor_overrides={"device_processor": {"device": dev}})


@torch.no_grad()
def prefix(batch):
    images, img_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    embs, pad, att = model.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                                        batch[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks)
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
        position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
    return pad, pkv


@torch.no_grad()
def velocity(pad, pkv, x, t):
    """One expert forward (same as PI05Pytorch.denoise_step): predicted velocity for the 50 action tokens."""
    emb, spad, satt, adarms = model.embed_suffix(x, torch.full((1,), t, device=dev))
    k, plen = x.shape[1], pad.shape[1]
    mask = torch.cat([pad[:, None, :].expand(1, k, plen), make_att_2d_masks(spad, satt)], dim=2)
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
    out, _ = model.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(mask), position_ids=pad.sum(-1)[:, None] + torch.cumsum(spad, 1) - 1,
        past_key_values=clone_past_key_values(pkv), inputs_embeds=[None, emb], use_cache=False,
        adarms_cond=[None, adarms])
    return model.action_out_proj(out[1][:, -k:].float())


def unnorm(a):
    """(50, max_dim) normalized -> (50, 7) env action units, the way eval does it: slice to the real action dim,
    then the policy postprocessor (each of the 50 tokens treated as one (action_dim,) action of a batch)."""
    return post(a[:, :ADIM].clone()).float().cpu().numpy()


@torch.no_grad()
def trace(batch):
    pad, pkv = prefix(batch)
    g = torch.Generator(device=dev).manual_seed(SEED)
    x = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=g)
    rec = []
    for s in range(STEPS):
        t = 1.0 - s / STEPS
        v = velocity(pad, pkv, x, t)
        rec.append({"t": t, "x": x[0].clone(), "v": v[0].clone(), "x0": (x - t * v)[0].clone()})
        x = x - v / STEPS
    final = x[0]
    return rec, final


def pick_samples():
    """3 frames of one successful long-horizon episode: early (reach), middle, late (place)."""
    d = torch.load(ROLL, map_location="cpu", weights_only=False)
    eps = [i for i, e in enumerate(d["episodes"]) if e["success"] and e["suite"] == "libero_10"] or \
          [i for i, e in enumerate(d["episodes"]) if e["success"]]
    ep = eps[0]
    ss = sorted((s for s in d["samples"] if s["episode"] == ep), key=lambda s: s["step"])
    return [ss[int(f * (len(ss) - 1))] for f in (0.1, 0.5, 0.85)], d["episodes"][ep]


def path_xy(a):
    """Top-view end-effector path of a chunk: cumulative (dx, dy), starting at the origin."""
    return np.vstack([[0, 0], np.cumsum(a[:, :2], axis=0)])


def draw_path(ax, r, fin, s):
    xs, x0 = path_xy(r["x"]), path_xy(r["x0"])
    ax.plot(*path_xy(fin).T, color=INK, lw=1, ls="--", zorder=2)
    ax.plot(*xs.T, color=MUTED, lw=1, zorder=1)
    ax.plot(*x0.T, color=BLUE, lw=2, zorder=3)
    idx = np.arange(5, FULL + 1, 5)
    ax.quiver(xs[idx, 0], xs[idx, 1], x0[idx, 0] - xs[idx, 0], x0[idx, 1] - xs[idx, 1], angles="xy",
              scale_units="xy", scale=1, color=BLUE, alpha=0.45, width=0.006, zorder=2)
    ax.set_title(f"step {s + 1}  (t={r['t']:.1f})", fontsize=10, color=INK)
    ax.set_aspect("equal", adjustable="datalim")
    ax.tick_params(labelsize=7, colors=INK2)
    for sp in ax.spines.values():
        sp.set_color(GRID)


summary = {}
samples, ep = pick_samples()
for smp in samples:
    tag = f"{smp['suite']}_t{smp['task_id']}_ep{smp['episode']}_step{smp['step']}"
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
    rec, final = trace(batch)
    for r in rec:
        r.update(xu=unnorm(r["x"]), x0u=unnorm(r["x0"]), vn=float(r["v"][:, :ADIM].norm(dim=-1).mean()))
    fin = unnorm(final)
    img = smp["batch"]["observation.images.image"][0].float().permute(1, 2, 0).numpy()
    img = np.clip(img if img.max() <= 1.5 else img / 255, 0, 1)

    # 1) path small multiples
    fig, axes = plt.subplots(2, 6, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1.1, 1, 1, 1, 1, 1]})
    axes[0, 0].imshow(img); axes[0, 0].set_title("observation", fontsize=10, color=INK); axes[0, 0].axis("off")
    axes[1, 0].axis("off")
    axes[1, 0].text(0, 0.95, "top view of the chunk's\nend-effector path\n(cumulative dx, dy)\n\n"
                    "gray  : x_s (current noisy chunk)\nblue  : x0hat_s = model's predicted\n        clean chunk at step s\n"
                    "arrows: x_s -> x0hat_s\n        (= -t * velocity)\ndashed: final output", fontsize=9,
                    va="top", color=INK, family="monospace")
    for s, r in enumerate(rec):
        draw_path(axes[s // 5, 1 + s % 5], {"x": r["xu"], "x0": r["x0u"], "t": r["t"]}, fin, s)
    fig.suptitle(f"pi0.5 denoising, {tag} (seed {SEED}): predicted chunk per Euler step", color=INK)
    fig.tight_layout()
    fig.savefig(OUT / f"{tag}_path.png", dpi=140, facecolor="white")
    plt.close(fig)

    # 2) per-dimension convergence of x0hat
    fig, axes = plt.subplots(1, ADIM, figsize=(18, 3.2), sharex=True)
    for j, ax in enumerate(axes):
        for s, r in enumerate(rec):
            ax.plot(r["x0u"][:, j], color=RAMP[s], lw=1.2, label=f"step {s + 1}" if j == 0 else None)
        ax.plot(fin[:, j], color=INK, lw=1.6, label="final" if j == 0 else None)
        ax.set_title(NAMES[j], fontsize=10, color=INK)
        ax.tick_params(labelsize=7, colors=INK2)
        ax.set_xlabel("action token", fontsize=8, color=INK2)
        for sp in ax.spines.values():
            sp.set_color(GRID)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="center right", fontsize=8, frameon=False)
    fig.suptitle(f"predicted clean chunk x0hat_s per step (light = early, dark = late), {tag}", color=INK)
    fig.tight_layout(rect=(0, 0, 0.94, 1))
    fig.savefig(OUT / f"{tag}_dims.png", dpi=140, facecolor="white")
    plt.close(fig)

    # 3) animation of the path
    frames = []
    allp = np.vstack([path_xy(a) for r in rec for a in (r["xu"], r["x0u"])] + [path_xy(fin)])
    lo, hi = allp.min(0), allp.max(0)
    for s, r in enumerate(rec):
        fig, (a0, a1) = plt.subplots(1, 2, figsize=(9, 4.4), gridspec_kw={"width_ratios": [1, 1.2]})
        a0.imshow(img); a0.axis("off")
        draw_path(a1, {"x": r["xu"], "x0": r["x0u"], "t": r["t"]}, fin, s)
        a1.set_xlim(lo[0], hi[0]); a1.set_ylim(lo[1], hi[1])
        fig.tight_layout()
        fig.canvas.draw()
        frames.append(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
        plt.close(fig)
    imageio.mimsave(OUT / f"{tag}_path.gif", frames + [frames[-1]] * 3, duration=0.7, loop=0)

    summary[tag] = [{"step": s + 1, "t": r["t"], "mean_abs_x0hat_minus_final": float(np.abs(r["x0u"] - fin).mean()),
                     "mean_abs_x_minus_final": float(np.abs(r["xu"] - fin).mean()), "mean_norm_v": r["vn"]}
                    for s, r in enumerate(rec)]
    print(tag, " ".join(f"{e['mean_abs_x0hat_minus_final']:.4f}" for e in summary[tag]), flush=True)

json.dump({"episode": ep, "seed": SEED, "per_step": summary}, open(OUT / "denoise_viz.json", "w"), indent=1)
print("saved to", OUT)
