"""Accelerator-view workload of pi0.5 on one real LIBERO observation:
params per component, MACs per stage (FlopCounterMode, matmul/conv only), weight & KV bytes,
real (unmasked) token counts, and the user's truncation design (K kept, 50-K cached K/V).
"""

import sys
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.argv += [] if len(sys.argv) > 1 else ["./vla_models/pi05_libero_finetuned"]
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0].replace(
    'task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0]"))

name, raw = observations[0]
batch = pre(env_pre(dict(raw)))

# ---------------- params ----------------
groups = defaultdict(int)
for n, p in model.named_parameters():
    if ".vision_tower." in n:
        g = "vision (SigLIP)"
    elif "multi_modal_projector" in n:
        g = "projector"
    elif "embed_tokens" in n:
        g = "VLM token embedding table (lookup only)"
    elif "paligemma" in n and "language_model" in n:
        g = "VLM Gemma-2B layers"
    elif "gemma_expert" in n:
        g = "action expert layers" if ".layers." in n else "action expert other"
    else:
        g = "action in/out proj + time MLP"
    groups[g] += p.numel()
expert_detail = defaultdict(int)
for n, p in model.paligemma_with_expert.gemma_expert.named_parameters():
    key = n.split(".layers.")[-1].split(".", 1)[-1] if ".layers." in n else n
    key = key.replace(".weight", "").replace(".bias", "")
    expert_detail[key] += p.numel()

print("\n== parameters (M) ==")
for g, v in groups.items():
    print(f"  {g:42s} {v / 1e6:8.1f}")
print("  action expert per-kind (all 18 layers):")
for k, v in sorted(expert_detail.items(), key=lambda kv: -kv[1]):
    print(f"    {k:40s} {v / 1e6:8.2f}")


def macs(fn):
    with FlopCounterMode(display=False) as fc:
        out = fn()
    return fc.get_total_flops() / 2, out


with torch.inference_mode():
    images, img_masks = policy._preprocess_images(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    m_embed, (embs, pad, att) = macs(lambda: model.embed_prefix(images, img_masks, tokens, masks))
    a4d = prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    m_vlm, (_, pkv) = macs(lambda: model.paligemma_with_expert.forward(
        attention_mask=a4d, position_ids=torch.cumsum(pad, dim=1) - 1,
        past_key_values=None, inputs_embeds=[embs, None], use_cache=True))
    plen = pad.shape[1]
    x50 = torch.randn(1, FULL, cfg.max_action_dim, device=dev)
    m_step = {}
    for k in [1, 8, 23, 50]:
        m_step[k], _ = macs(lambda k=k: expert_step(pad, pkv, x50[:, :k], 0.9, 0))
    _, c50 = expert_step(pad, pkv, x50, 0.9, 0)
    KEEP = 23
    cache_tail = keep_cached_tail(c50, plen, KEEP)
    m_design, _ = macs(lambda: expert_step(pad, cache_tail, x50[:, :KEEP], 0.8, FULL - KEEP))

kv_bytes = sum(kk.numel() * kk.element_size() + vv.numel() * vv.element_size() for kk, vv, _ in pkv)
tail_bytes = sum(kk.numel() * kk.element_size() + vv.numel() * vv.element_size() for kk, vv, _ in cache_tail) - kv_bytes
expert_params = groups["action expert layers"] + groups["action expert other"]
n_img_real = sum(int(m.sum()) for m in img_masks)
n_lang_real = int(masks.sum())

print("\n== tokens ==")
print(f"  prefix length {plen} = 3 images x 256 + {tokens.shape[1]} language slots")
print(f"  real (unmasked): images {n_img_real} of {len(img_masks)} (img masks {[int(m.sum()) for m in img_masks]}),"
      f" language {n_lang_real} of {tokens.shape[1]} -> {int(pad.sum())} of {plen} keys are real")

G = 1e9
print("\n== MACs (matmul/conv only) ==")
print(f"  embed_prefix (SigLIP x3 + projector) : {m_embed / G:8.1f} GMAC")
print(f"  VLM Gemma-2B prefix ({plen} tok)      : {m_vlm / G:8.1f} GMAC")
for k, v in m_step.items():
    print(f"  expert step, K={k:2d} (no cached)      : {v / G:8.2f} GMAC")
print(f"  expert step, K=23 + 27 cached K/V    : {m_design / G:8.2f} GMAC")
slope = (m_step[50] - m_step[1]) / 49
fixed = m_step[1] - slope
print(f"  -> per-token {slope / 1e6:.1f} MMAC/token/step, K-independent {fixed / 1e6:.1f} MMAC/step")

base = m_embed + m_vlm + 10 * m_step[50]
prop = m_embed + m_vlm + 2 * m_step[50] + 8 * m_design
exp_base, exp_prop = 10 * m_step[50], 2 * m_step[50] + 8 * m_design
print(f"\n  per inference: baseline {base / G:7.1f} GMAC | proposal {prop / G:7.1f} GMAC")
print(f"  expert share of baseline MACs: {100 * exp_base / base:.1f}%")
print(f"  expert MAC saving {100 * (1 - exp_prop / exp_base):.1f}% -> whole-inference MAC saving {100 * (1 - prop / base):.1f}%")

print("\n== bytes ==")
for bits, nm in [(16, "bf16"), (8, "int8"), (4, "int4")]:
    print(f"  expert weights {nm:5s}: {expert_params * bits / 8 / 1e6:8.1f} MB  (streamed once per denoise step if not on-chip)")
print(f"  VLM+vision weights bf16: {(groups['vision (SigLIP)'] + groups['projector'] + groups['VLM Gemma-2B layers']) * 2 / 1e6:8.1f} MB (once per inference)")
print(f"  prefix KV cache (bf16, 18 layers): {kv_bytes / 1e6:6.2f} MB (read every denoise step)")
print(f"  extra cached K/V for 27 dropped tokens: {tail_bytes / 1e6:6.3f} MB")

print("\n== arithmetic intensity of one expert step (MAC per DRAM byte, weights streamed) ==")
for bits, nm in [(16, "bf16"), (8, "int8")]:
    wb = expert_params * bits / 8
    for k, m in [(50, m_step[50]), (23, m_design)]:
        print(f"  {nm}: K={k:2d}: {m / (wb + kv_bytes):6.1f} MAC/B")
