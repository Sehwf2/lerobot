"""Check two lossless accelerator optimizations on a real LIBERO observation.

1. Padding skip: drop the masked empty-camera image (no SigLIP) and the masked language padding
   from the prefix entirely -> shorter VLM sequence and fewer expert attention keys.
2. adaRMS precompute: modulation = dense(time_emb) depends only on the timestep, so with a fixed
   10-step schedule the per-step scale/shift/gate can be tabulated offline.
"""

import sys
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

sys.argv += [] if len(sys.argv) > 1 else ["./vla_models/pi05_libero_finetuned"]
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0].replace(
    'task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0,1,2]"))


def macs(fn):
    with FlopCounterMode(display=False) as fc:
        out = fn()
    return fc.get_total_flops() / 2, out


@torch.no_grad()
def prefix_reduced(batch):
    images, img_masks = policy._preprocess_images(batch)
    real = [(im, m) for im, m in zip(images, img_masks) if bool(m.all())]
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    embs, pad, att = model.embed_prefix([r[0] for r in real], [r[1] for r in real], tokens, masks)
    keep = pad[0]
    embs, pad, att = embs[:, keep], pad[:, keep], att[:, keep]
    a4d = prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=a4d, position_ids=torch.cumsum(pad, dim=1) - 1,
        past_key_values=None, inputs_embeds=[embs, None], use_cache=True,
    )
    return pad, pkv


G = 1e9
for name, raw in observations:
    batch = pre(env_pre(dict(raw)))
    with torch.inference_mode():
        m_pre_full, (pad, pkv) = macs(lambda: prefix(batch))
        m_pre_red, (pad_r, pkv_r) = macs(lambda: prefix_reduced(batch))
        m_exp_full, _ = macs(lambda: expert_step(pad, pkv, torch.zeros(1, FULL, cfg.max_action_dim, device=dev), 0.9, 0))
        m_exp_red, _ = macs(lambda: expert_step(pad_r, pkv_r, torch.zeros(1, FULL, cfg.max_action_dim, device=dev), 0.9, 0))
        diffs, nat = [], []
        for s in range(4):
            g = torch.Generator(dev).manual_seed(s)
            n = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=g)
            a, b = run(pad, pkv, n, "full"), run(pad_r, pkv_r, n, "full")
            diffs.append((a[..., :7] - b[..., :7]).abs())
            if s:
                nat.append((a[..., :7] - prev[..., :7]).abs().mean().item())
            prev = a
    d = torch.stack(diffs)
    print(f"\n[{name}] prefix tokens {pad.shape[1]} -> {pad_r.shape[1]}")
    print(f"  prefix MACs  {m_pre_full / G:7.1f} -> {m_pre_red / G:7.1f} GMAC ({100 * (1 - m_pre_red / m_pre_full):.1f}% less)")
    print(f"  expert step  {m_exp_full / G:7.2f} -> {m_exp_red / G:7.2f} GMAC ({100 * (1 - m_exp_red / m_exp_full):.1f}% less)")
    print(f"  prefix KV    {sum(k.numel() * 2 * 2 for k, _, _ in pkv) / 1e6:6.2f} -> {sum(k.numel() * 2 * 2 for k, _, _ in pkv_r) / 1e6:6.2f} MB")
    print(f"  action diff full vs padding-skip (same noise): mean {d.mean().item():.2e}, max {d.max().item():.2e}"
          f" | natural seed-to-seed {sum(nat) / len(nat):.3f}")

# adaRMS: modulation depends only on the timestep
with torch.inference_mode():
    xs = [torch.randn(1, FULL, cfg.max_action_dim, device=dev) for _ in range(2)]
    t = torch.full((1,), 0.7, device=dev)
    cfg.chunk_size = FULL
    c0 = model.embed_suffix(xs[0], t)[3]
    c1 = model.embed_suffix(xs[1], t)[3]
    print(f"\nadaRMS cond for two different x_t at same t: max diff {(c0 - c1).abs().max().item():.1e}, shape {tuple(c0.shape)}")
    n_dense = sum(m.dense.weight.numel() + m.dense.bias.numel()
                  for m in model.paligemma_with_expert.gemma_expert.modules() if getattr(m, "dense", None) is not None)
    table = 10 * sum(m.dense.out_features for m in model.paligemma_with_expert.gemma_expert.modules() if getattr(m, "dense", None) is not None)
    print(f"adaRMS dense params {n_dense / 1e6:.1f} M ({n_dense * 2 / 1e6:.0f} MB bf16 streamed per step)"
          f" -> precomputed table for 10 steps: {table * 2 / 1e6:.2f} MB bf16")
