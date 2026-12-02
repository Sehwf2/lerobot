"""Time pi0.5 prefix (VLM) vs. denoising loop as a function of the number of action tokens.

Weights don't depend on chunk_size (per-token in/out projections + RoPE positions), so running the
expert with K < 50 action tokens is just a shorter suffix. Dummy inputs: latency only, no accuracy.
"""

import sys
import time

import torch

from lerobot.policies.common.flow_matching import euler_integrate
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, prepare_attention_masks_4d

path = sys.argv[1]
dev = "cuda"
policy = PI05Policy.from_pretrained(path).to(dev).eval()
model = policy.model
cfg = model.config
print("chunk_size", cfg.chunk_size, "steps", cfg.num_inference_steps, "dtype", cfg.dtype)

n_img = 3
images = [torch.rand(1, 3, 224, 224, device=dev) * 2 - 1 for _ in range(n_img)]
img_masks = [torch.ones(1, dtype=torch.bool, device=dev) for _ in range(n_img)]
tokens = torch.randint(0, 1000, (1, cfg.tokenizer_max_length), device=dev)
masks = torch.ones(1, cfg.tokenizer_max_length, dtype=torch.bool, device=dev)


def sync():
    torch.cuda.synchronize()


@torch.no_grad()
def prefix():
    embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks)
    a2d = prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=a2d,
        position_ids=torch.cumsum(pad, dim=1) - 1,
        past_key_values=None,
        inputs_embeds=[embs, None],
        use_cache=True,
    )
    return pad, pkv


@torch.no_grad()
def denoise(pad, pkv, k, steps):
    cfg.chunk_size = k
    noise = torch.randn(1, k, cfg.max_action_dim, device=dev)
    return euler_integrate(
        lambda x, t: model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=t),
        noise,
        steps,
    )


def timeit(fn, warmup=5, iters=30):
    for _ in range(warmup):
        fn()
    sync()
    ts = []
    for _ in range(iters):
        sync()
        t0 = time.perf_counter()
        fn()
        sync()
        ts.append((time.perf_counter() - t0) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


pad, pkv = prefix()
print(f"prefix tokens: {pad.shape[1]}")
t_prefix = timeit(prefix)
print(f"prefix (vision+VLM) median: {t_prefix:.1f} ms")

steps = cfg.num_inference_steps
per_step = {}
for k in [50, 40, 32, 23, 16, 8]:
    t = timeit(lambda k=k: denoise(pad, pkv, k, steps))
    per_step[k] = t / steps
    print(f"K={k:2d}: 10-step denoise {t:6.1f} ms  ({t / steps:5.2f} ms/step)")

full = per_step[50] * steps
hybrid = 2 * per_step[50] + 8 * per_step[23]
print(f"\nfull 50x10           : denoise {full:6.1f} ms, total {t_prefix + full:6.1f} ms")
print(f"proposal 50x2 + 23x8 : denoise {hybrid:6.1f} ms, total {t_prefix + hybrid:6.1f} ms")
print(f"denoise saving {100 * (1 - hybrid / full):.1f}%, end-to-end saving {100 * (1 - (t_prefix + hybrid) / (t_prefix + full)):.1f}%")
