"""Clean latency of one pi0.5 action-expert denoise step vs batch size (1 / 2 / 5 / 10 = Picard window), to decide
whether Picard iteration (one batch-10 forward per iteration) can beat 10 sequential batch-1 steps.

Modes (all share the same prefix KV cache, built once per batch size; no lerobot code is modified):
  lerobot  PI05Pytorch.denoise_step as is: clones the prefix KV cache on every call, eager attention
  noclone  same math, no KV clone (the cache is cropped back to the prefix after each call), eager attention
  sdpa     noclone + scaled_dot_product_attention instead of eager
  graph    sdpa captured once in a CUDA graph (removes Python / kernel-launch overhead) and replayed
Correctness: max |v_mode - v_lerobot| at batch 10 is printed for every mode.
Also times the VLM prefix (eager, as used everywhere else). Median of 50 timed calls after 10 warm-ups (CUDA events).
(graph: suffix mask / positions precomputed outside the graph, see step_static)
Output eval_logs/picard/latency_clean.json
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g> uv run python vla_benchmarks/quant_scripts/picard_latency.py [model]
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy
from lerobot.policies.common.vla_utils import create_sinusoidal_pos_embedding, make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
OUT = Path("eval_logs/picard")
OUT.mkdir(parents=True, exist_ok=True)
dev, T = "cuda", 10
BATCHES = (1, 2, 5, 10)
policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
H, AD = cfg.chunk_size, cfg.max_action_dim
pwe = model.paligemma_with_expert
smp = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)["samples"][0]
batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}


def timeit(fn, n=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    ms = []
    for _ in range(n):
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        ms.append(a.elapsed_time(b))
    return float(np.median(ms))


@torch.no_grad()
def prefix(reps):
    images, img_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    embs, pad, att = model.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                                        batch[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks)
    if reps > 1:
        embs, pad, att = embs.expand(reps, -1, -1).contiguous(), pad.expand(reps, -1), att.expand(reps, -1)
    pwe.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = pwe.forward(attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                         position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                         inputs_embeds=[embs, None], use_cache=True)
    return pad, pkv


@torch.no_grad()
def step_noclone(pad, pkv, x, t, attn):
    """PI05Pytorch.denoise_step without the KV clone; the expert's attention appends the suffix K/V to the cache,
    so the cache is cropped back to the prefix afterwards."""
    suffix_embs, suffix_pad, suffix_att, adarms = model.embed_suffix(x, t)
    B, S, P = pad.shape[0], suffix_pad.shape[1], pad.shape[1]
    full = torch.cat([pad[:, None, :].expand(B, S, P), make_att_2d_masks(suffix_pad, suffix_att)], dim=2)
    pos = torch.sum(pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1
    pwe.gemma_expert.model.config._attn_implementation = attn
    mask = full[:, None] if attn == "sdpa" else prepare_attention_masks_4d(full)   # sdpa: boolean (True = attend)
    out, _ = pwe.forward(attention_mask=mask, position_ids=pos, past_key_values=pkv,
                         inputs_embeds=[None, suffix_embs], use_cache=False, adarms_cond=[None, adarms])
    pkv.crop(P)
    return model.action_out_proj(out[1][:, -cfg.chunk_size:].to(torch.float32))


@torch.no_grad()
def step_static(pad, pkv, x, t, mask, pos):
    """sdpa step with the suffix mask / positions precomputed (embed_suffix builds its mask with torch.tensor(list),
    a host-to-device copy that CUDA graphs cannot capture). Same math as model.embed_suffix + step_noclone."""
    time_emb = create_sinusoidal_pos_embedding(t, model.action_in_proj.out_features, min_period=cfg.min_period,
                                               max_period=cfg.max_period, device=t.device).type(t.dtype)
    action_emb = model.action_in_proj(x)
    adarms = F.silu(model.time_mlp_out(F.silu(model.time_mlp_in(time_emb))))
    pwe.gemma_expert.model.config._attn_implementation = "sdpa"
    out, _ = pwe.forward(attention_mask=mask, position_ids=pos, past_key_values=pkv,
                         inputs_embeds=[None, action_emb], use_cache=False, adarms_cond=[None, adarms])
    pkv.crop(pad.shape[1])
    return model.action_out_proj(out[1][:, -cfg.chunk_size:].to(torch.float32))


def static_mask_pos(pad, B):
    suffix_pad = torch.ones(B, cfg.chunk_size, dtype=torch.bool, device=dev)
    suffix_att = torch.zeros(B, cfg.chunk_size, device=dev)
    suffix_att[:, 0] = 1
    S, P = cfg.chunk_size, pad.shape[1]
    full = torch.cat([pad[:, None, :].expand(B, S, P), make_att_2d_masks(suffix_pad, suffix_att)], dim=2)
    return full[:, None], torch.sum(pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1


res = {"gpu": torch.cuda.get_device_name(), "step_ms": {}, "max_abs_diff_vs_lerobot_b10": {}}
with torch.no_grad():
    pad1, pkv1 = prefix(1)
    res["prefix_ms"] = timeit(lambda: prefix(1), n=20)
    for B in BATCHES:
        pad, pkv = prefix(B) if B > 1 else (pad1, pkv1)
        x = torch.randn(B, H, AD, device=dev)
        t = torch.linspace(1.0, 0.1, T, device=dev)[:B] if B > 1 else torch.ones(1, device=dev)
        ref = model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=t)
        r = {"lerobot": timeit(lambda: model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=t)),
             "noclone": timeit(lambda: step_noclone(pad, pkv, x, t, "eager")),
             "sdpa": timeit(lambda: step_noclone(pad, pkv, x, t, "sdpa"))}
        diffs = {"noclone": float((step_noclone(pad, pkv, x, t, "eager") - ref).abs().max()),
                 "sdpa": float((step_noclone(pad, pkv, x, t, "sdpa") - ref).abs().max())}
        # CUDA graph of the sdpa step with static input / output buffers
        try:
            xs, tsb = x.clone(), t.clone()
            mk, ps = static_mask_pos(pad, B)
            diffs["static_eager_vs_sdpa"] = float((step_static(pad, pkv, xs, tsb, mk, ps)
                                                   - step_noclone(pad, pkv, x, t, "sdpa")).abs().max())
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(3):
                    step_static(pad, pkv, xs, tsb, mk, ps)
            torch.cuda.current_stream().wait_stream(s)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                vs = step_static(pad, pkv, xs, tsb, mk, ps)
            pkv.crop(pad.shape[1])
            g.replay()
            torch.cuda.synchronize()
            diffs["graph"] = float((vs - ref).abs().max())
            r["graph"] = timeit(g.replay)
            del g
        except Exception as e:  # noqa: BLE001
            r["graph"] = None
            diffs["graph_error"] = repr(e)[:200]
        res["step_ms"][B] = r
        if B == 10:
            res["max_abs_diff_vs_lerobot_b10"] = diffs
        print(B, r, diffs, flush=True)
        del pad, pkv
        torch.cuda.empty_cache()

# derived: sequential 10 steps vs Picard K iterations (+1 batch-1 step for the onestep warm start)
d = {}
for mode in ("lerobot", "noclone", "sdpa", "graph"):
    s1, s10 = res["step_ms"][1][mode], res["step_ms"][10][mode]
    if s1 is None or s10 is None:
        continue
    d[mode] = {"b10_over_b1": round(s10 / s1, 2), "sequential_10_ms": round(10 * s1, 2),
               **{f"picard_K{k}_ms": round(k * s10, 2) for k in (2, 3, 4, 5)},
               **{f"onestep_K{k}_ms": round(s1 + k * s10, 2) for k in (2, 3, 4)},
               "breakeven_K_zero": round(10 * s1 / s10, 2), "breakeven_K_onestep": round(9 * s1 / s10, 2)}
res["derived"] = d
json.dump(res, open(OUT / "latency_clean.json", "w"), indent=1)
print(json.dumps(res, indent=1))
