"""Latency breakdown of SmolVLA (lerobot/smolvla_base) inference, for comparison with pi0.5 (picard_latency.py).

Times (median of n calls, CUDA events / perf_counter on CPU), batch 1 unless stated:
  embed_prefix   vision encoder + connector + language/state embedding
  prefix_fwd     VLM forward over the prefix (builds the KV cache used by the expert)
  step_b1        one expert denoise step (chunk 50)          -> sequential 10 steps = 10 x step_b1
  step_b10       one expert denoise step at batch 10         -> one Picard iteration
  sample_actions full lerobot sample_actions (prefix + 10 Euler steps), as used at inference
Inputs are random (latency only): 3 cameras at resize_imgs_with_padding, max-length language tokens, state.
Also prints parameter counts of the VLM part and of the action expert and the prefix length.
VLM weights come from the SmolVLA checkpoint (load_vlm_weights=False only skips re-loading the SmolVLM2 backbone).
Output eval_logs/picard/smolvla_latency_<device>.json
usage: CUDA_VISIBLE_DEVICES=<g> uv run python vla_benchmarks/quant_scripts/smolvla_latency.py [cuda|cpu] [model]
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, make_att_2d_masks

dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
path = sys.argv[2] if len(sys.argv) > 2 else "./vla_models/smolvla_base"
N = 30 if dev == "cuda" else 3
OUT = Path("eval_logs/picard")
OUT.mkdir(parents=True, exist_ok=True)
cfg = PreTrainedConfig.from_pretrained(path)
cfg.load_vlm_weights = False
cfg.device = dev
policy = SmolVLAPolicy.from_pretrained(path, config=cfg).to(dev).eval()
m = policy.model
C = m.config


def timeit(fn, n=N, warm=3):
    for _ in range(warm):
        fn()
    ms = []
    for _ in range(n):
        if dev == "cuda":
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize(); ms.append(a.elapsed_time(b))
        else:
            t = time.perf_counter(); fn(); ms.append((time.perf_counter() - t) * 1e3)
    return float(np.median(ms))


def inputs(B):
    h, w = C.resize_imgs_with_padding
    n_img = sum(1 for f in C.input_features.values() if str(f.type).endswith("VISUAL"))
    images = [torch.rand(B, 3, h, w, device=dev) * 2 - 1 for _ in range(n_img)]
    img_masks = [torch.ones(B, dtype=torch.bool, device=dev) for _ in range(n_img)]
    lang = torch.randint(0, 1000, (B, C.tokenizer_max_length), device=dev)
    lang_m = torch.ones(B, C.tokenizer_max_length, dtype=torch.bool, device=dev)
    state = torch.randn(B, C.max_state_dim, device=dev)
    return images, img_masks, lang, lang_m, state


@torch.no_grad()
def prefix(B):
    images, img_masks, lang, lang_m, state = inputs(B)
    embs, pad, att = m.embed_prefix(images, img_masks, lang, lang_m, state=state)
    _, pkv = m.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att),
                                       position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None,
                                       inputs_embeds=[embs, None], use_cache=C.use_cache)
    return embs, pad, att, pkv


res = {"device": torch.cuda.get_device_name() if dev == "cuda" else "cpu", "model": path}
with torch.no_grad():
    vlm_p = sum(p.numel() for p in m.vlm_with_expert.vlm.parameters())
    exp_p = sum(p.numel() for p in m.vlm_with_expert.lm_expert.parameters())
    tot_p = sum(p.numel() for p in m.parameters())
    res["params_M"] = {"vlm_part": round(vlm_p / 1e6, 1), "expert": round(exp_p / 1e6, 1), "total": round(tot_p / 1e6, 1)}
    res["dtype"] = str(next(m.vlm_with_expert.lm_expert.parameters()).dtype)
    images, img_masks, lang, lang_m, state = inputs(1)
    res["embed_prefix_ms"] = timeit(lambda: m.embed_prefix(images, img_masks, lang, lang_m, state=state))
    embs, pad, att = m.embed_prefix(images, img_masks, lang, lang_m, state=state)
    res["prefix_len"] = int(pad.shape[1])
    am, pos = make_att_2d_masks(pad, att), torch.cumsum(pad, dim=1) - 1
    res["prefix_fwd_ms"] = timeit(lambda: m.vlm_with_expert.forward(attention_mask=am, position_ids=pos,
                                                                    past_key_values=None, inputs_embeds=[embs, None],
                                                                    use_cache=C.use_cache))
    for B in (1, 10):
        _, padB, _, pkvB = prefix(B)
        x = torch.randn(B, C.chunk_size, C.max_action_dim, device=dev)
        t = torch.linspace(1.0, 0.1, 10, device=dev)[:B] if B > 1 else torch.ones(1, device=dev)
        res[f"step_b{B}_ms"] = timeit(lambda: m.denoise_step(prefix_pad_masks=padB, past_key_values=pkvB, x_t=x,
                                                             timestep=t))
    res["sample_actions_ms"] = timeit(lambda: m.sample_actions(images, img_masks, lang, lang_m, state), n=max(N // 3, 2))
res["sequential_10_ms"] = round(10 * res["step_b1_ms"], 2)
res["b10_over_b1"] = round(res["step_b10_ms"] / res["step_b1_ms"], 2)
pre = res["embed_prefix_ms"] + res["prefix_fwd_ms"]
res["share_denoise_of_total"] = round(res["sequential_10_ms"] / (pre + res["sequential_10_ms"]), 3)
for k in (2, 3, 4):
    res[f"onestep_picard_K{k}_ms"] = round(res["step_b1_ms"] + k * res["step_b10_ms"], 2)
json.dump(res, open(OUT / f"smolvla_latency_{dev}.json", "w"), indent=1)
print(json.dumps(res, indent=1))
