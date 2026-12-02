"""T-GATE-style attention reuse in pi0.5's action expert, offline action error (follow-up to attn_convergence.py).

T-GATE (arXiv 2404.02747 Sec. 5): run the first m inference steps normally, cache the cross-attention output at
step m, reuse it for steps m+1..N (no cross-attention computed). pi0.5's expert has one joint softmax over
[prefix keys (images+language) | 50 action keys], so the cross part is cached in normalized form and recombined
exactly with the freshly computed self part:
    Z_p = logsumexp_prefix(q k_p / sqrt d + mask),  U_p = softmax_prefix(.) V_p        (cached at step m)
    Z_s, U_s from the current step's action keys
    out = a U_p + (1 - a) U_s,  a = sigmoid(Z_p - Z_s)                                  (= joint softmax if Z_p,U_p are current)
Modes per gate step m in 1..9:
    cross : reuse (Z_p, U_p) of step m for steps > m; self part fresh   -> skips QK^T and AV over the 968 prefix keys
    full  : reuse the whole attention output of step m for steps > m     -> skips attention entirely
    check : recombine with the CURRENT step's (Z_p, U_p) every step       -> numerical floor of the recombination
Metric (same as the quantization studies): mean |a - a_ref| over the first 10 actions x 7 dims, normalized action
space, same noise; ref = unmodified bf16 run. Reference points: seed-to-seed variation (different noise), and
closed-loop anchors from the quant studies (~0.06 -> SR unchanged, ~0.09 -> -7 pt).
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    uv run python vla_benchmarks/quant_scripts/attn_gate.py [model] [frame_stride]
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
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
STRIDE = int(sys.argv[2]) if len(sys.argv) > 2 else 3
OUT = Path("eval_logs/attn_gate")
OUT.mkdir(parents=True, exist_ok=True)
dev, STEPS, NA = "cuda", 10, 10   # NA: executed actions scored

policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
H = cfg.chunk_size
expert_attn = {id(l.self_attn): i for i, l in enumerate(model.paligemma_with_expert.gemma_expert.model.layers)}

# ---- attention override (transformers file untouched) ---------------------------------------------------------
G = {"mode": "exact", "step": 0, "m": 0, "cache": {}}
_orig_eager = mg.eager_attention_forward


def _split(module, query, key, value, attention_mask, scaling):
    k = mg.repeat_kv(key, module.num_key_value_groups).float()
    v = mg.repeat_kv(value, module.num_key_value_groups).float()
    q = query.float()
    logits = (q @ k.transpose(2, 3)) * scaling
    if attention_mask is not None:
        logits = logits + attention_mask[..., : k.shape[-2]].float()
    P = k.shape[-2] - H
    lp, ls = logits[..., :P], logits[..., P:]
    Zp, Zs = torch.logsumexp(lp, -1, keepdim=True), torch.logsumexp(ls, -1, keepdim=True)
    Up, Us = torch.softmax(lp, -1) @ v[:, :, :P], torch.softmax(ls, -1) @ v[:, :, P:]
    return Zp, Up, Zs, Us


def _combine(Zp, Up, Zs, Us, dtype):
    a = torch.sigmoid(Zp - Zs)
    return (a * Up + (1 - a) * Us).to(dtype).transpose(1, 2).contiguous()


def _gated_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    li = expert_attn.get(id(module))
    mode, s, m = G["mode"], G["step"], G["m"]
    if li is None or mode == "exact":
        return _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    if mode == "check":
        Zp, Up, Zs, Us = _split(module, query, key, value, attention_mask, scaling)
        return _combine(Zp, Up, Zs, Us, query.dtype), None
    if s < m:                                                    # steps before the gate step: unmodified
        return _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    if s == m:                                                   # gate step: compute normally and cache
        out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
        Zp, Up, _, _ = _split(module, query, key, value, attention_mask, scaling)
        G["cache"][li] = {"Zp": Zp, "Up": Up, "out": out}
        return out, w
    c = G["cache"][li]                                           # steps after the gate step: reuse
    if mode == "full":
        return c["out"], None
    _, _, Zs, Us = _split(module, query, key, value, attention_mask, scaling)   # (prefix logits unused below)
    return _combine(c["Zp"], c["Up"], Zs, Us, query.dtype), None


mg.eager_attention_forward = _gated_eager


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
def run(pad, pkv, noise, mode="exact", m=0):
    """10 Euler steps (same as euler_integrate); gate step m is 1-indexed (steps 1..m exact, reuse from m+1)."""
    G.update(mode=mode, m=m - 1, cache={})
    x = noise.clone()
    for s in range(STEPS):
        G["step"] = s
        v = model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x,
                               timestep=torch.full((1,), 1.0 - s / STEPS, dtype=torch.float32, device=dev))
        x = x - v / STEPS
    G["mode"] = "exact"
    return x[0, :NA, :7].float()


data = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)
samples = data["samples"][::STRIDE]
GATES = list(range(1, STEPS))
err = {"cross": np.zeros((len(samples), len(GATES))), "full": np.zeros((len(samples), len(GATES)))}
err_check, err_seed = np.zeros(len(samples)), np.zeros(len(samples))
t0 = time.time()
for i, smp in enumerate(samples):
    batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
    pad, pkv = prefix(batch)
    g = torch.Generator(device=dev).manual_seed(i)
    noise = torch.randn(1, H, cfg.max_action_dim, device=dev, generator=g)
    ref = run(pad, pkv, noise)
    err_check[i] = float((run(pad, pkv, noise, "check") - ref).abs().mean())
    g2 = torch.Generator(device=dev).manual_seed(10_000 + i)
    err_seed[i] = float((run(pad, pkv, torch.randn(1, H, cfg.max_action_dim, device=dev, generator=g2)) - ref).abs().mean())
    for mode in ("cross", "full"):
        for j, m in enumerate(GATES):
            err[mode][i, j] = float((run(pad, pkv, noise, mode, m) - ref).abs().mean())
    if i % 10 == 0:
        print(f"[{i + 1}/{len(samples)}] {time.time() - t0:.0f}s check {err_check[:i + 1].mean():.5f} "
              f"cross {np.round(err['cross'][:i + 1].mean(0), 4).tolist()}", flush=True)

# analytic share of expert MACs that the cross reuse removes (per layer per step after the gate)
P_tok, nh, hd = 968, 8, 256
lin = 50 * 2048 * 1024 + 2 * 50 * 256 * 1024 + 50 * 1024 * 2048 + 2 * 50 * 4096 * 1024 + 50 * 1024 * 4096 + 2 * 3072 * 1024
att_prefix, att_self = 2 * nh * 50 * P_tok * hd, 2 * nh * 50 * 50 * hd
share_prefix = att_prefix / (lin + att_prefix + att_self)
share_all = (att_prefix + att_self) / (lin + att_prefix + att_self)
summary = {"frames": len(samples), "stride": STRIDE, "metric": "mean |a - a_ref|, first 10 actions x 7 dims, normalized",
           "gate_steps": GATES,
           "cross_mean": err["cross"].mean(0).round(5).tolist(), "cross_p90": np.percentile(err["cross"], 90, 0).round(5).tolist(),
           "full_mean": err["full"].mean(0).round(5).tolist(), "full_p90": np.percentile(err["full"], 90, 0).round(5).tolist(),
           "check_floor_mean": round(float(err_check.mean()), 6), "seed_to_seed_mean": round(float(err_seed.mean()), 5),
           "macs_share_prefix_attention_per_layer_step": round(share_prefix, 4),
           "macs_share_all_attention_per_layer_step": round(share_all, 4),
           "expert_macs_saved_cross": [round(share_prefix * (STEPS - m) / STEPS, 4) for m in GATES],
           "expert_macs_saved_full": [round(share_all * (STEPS - m) / STEPS, 4) for m in GATES]}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
np.savez(OUT / "attn_gate.npz", cross=err["cross"], full=err["full"], check=err_check, seed=err_seed)

INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"
fig, ax = plt.subplots(figsize=(8.5, 4.8))
for mode, c, lbl in (("cross", "#0969da", "reuse cross part (prefix attention) from step m"),
                     ("full", "#bf8700", "reuse whole attention output from step m")):
    ax.plot(GATES, err[mode].mean(0), "-o", color=c, lw=2, ms=5, label=lbl)
    ax.fill_between(GATES, np.percentile(err[mode], 10, 0), np.percentile(err[mode], 90, 0), color=c, alpha=0.12)
ax.axhline(0.06, color="#1a7f37", ls="--", lw=1); ax.text(9.05, 0.06, "~0.06: SR unchanged\n(2-bit r=1.75)", fontsize=8, color="#1a7f37", va="center")
ax.axhline(0.089, color="#cf222e", ls="--", lw=1); ax.text(9.05, 0.089, "~0.089: SR -7 pt\n(2-bit shift)", fontsize=8, color="#cf222e", va="center")
ax.set_yscale("log"); ax.set_xticks(GATES)
ax.set_xlabel("gate step m  (steps 1..m computed, m+1..10 reuse step m)", color=INK2)
ax.set_ylabel("offline action error (mean |Δa|)", color=INK2)
ax.set_title(f"pi0.5 T-GATE-style attention reuse, {len(samples)} LIBERO-10 frames (band: p10-p90)", color=INK, fontsize=11)
ax.grid(True, color=GRID, lw=0.6); ax.legend(fontsize=8, frameon=False, loc="upper right")
for sp in ax.spines.values(): sp.set_color(GRID)
fig.tight_layout(rect=(0, 0, 0.86, 1)); fig.savefig(OUT / "gate_error.png", dpi=150, facecolor="white")
print(json.dumps(summary, indent=1))
