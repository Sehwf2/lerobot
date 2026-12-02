"""Record pi0.5's predicted clean chunk x0hat at every Euler step for the same base noise as attn_entropy_tokens.py
(generator seed = frame index), so that per-step entropy features can be tested as early-exit signals.
Exit after step k = output x0hat_k = x_k - t_k v_k (one jump to t = 0) instead of finishing the 10 steps.
Saves x0hat (frame, step, 50, 7) and the final chunk (frame, 50, 7), normalized action space.
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g> uv run python vla_benchmarks/quant_scripts/early_exit_trace.py [model]
"""

import sys
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
OUT = Path("eval_logs/early_exit")
OUT.mkdir(parents=True, exist_ok=True)
dev, STEPS = "cuda", 10
policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=LiberoEnv(task="libero_10", task_ids=[0])).eval()
model, cfg = policy.model, policy.model.config
H, AD = cfg.chunk_size, cfg.max_action_dim
data = torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)
samples = data["samples"]
X0 = np.zeros((len(samples), STEPS, H, 7), dtype=np.float32)
FIN = np.zeros((len(samples), H, 7), dtype=np.float32)
t0 = time.time()
with torch.no_grad():
    for i, smp in enumerate(samples):
        batch = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in smp["batch"].items()}
        images, img_masks = policy._preprocess_images(batch)
        states, state_masks = policy._prepare_memory_states(batch)
        embs, pad, att = model.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS],
                                            batch[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks)
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
        _, pkv = model.paligemma_with_expert.forward(
            attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
            position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
        g = torch.Generator(device=dev).manual_seed(i)            # same base noise as the entropy runs
        x = torch.randn(1, H, AD, device=dev, generator=g)
        for s in range(STEPS):
            t = 1.0 - s / STEPS
            v = model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x,
                                   timestep=torch.full((1,), t, dtype=torch.float32, device=dev))
            X0[i, s] = (x - t * v)[0, :, :7].float().cpu().numpy()
            x = x - v / STEPS
        FIN[i] = x[0, :, :7].float().cpu().numpy()
        if i % 100 == 0:
            print(f"[{i + 1}/{len(samples)}] {time.time() - t0:.0f}s", flush=True)
np.save(OUT / "x0hat.npy", X0)
np.save(OUT / "final.npy", FIN)
print("max |x0hat_10 - final| =", float(np.abs(X0[:, -1] - FIN).max()), "(should be ~0)")
