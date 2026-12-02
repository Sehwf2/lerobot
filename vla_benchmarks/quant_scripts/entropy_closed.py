"""lerobot-eval (unmodified pi0.5, bf16) that records the action expert's attention entropy at every inference.

For every policy inference (one action chunk) and every Euler step / expert layer / query head it stores the
normalized entropy (-sum p log p / log #valid keys) of the attention of action-token queries 2, 5, 10, 15, plus the
mean over the executed tokens 0-9 and over all 50 tokens. Episode boundaries come from PI05Policy.reset (called by
lerobot-eval at the start of every rollout); success per episode is read afterwards from eval_info.json.
Output: <output_dir>/entropy_inferences.npz  E (n_inf, 10 steps, 18 layers, 8 heads, 6 = tok2,5,10,15,exec,all),
        episode (n_inf,), index_in_episode (n_inf,).
usage: same CLI as lerobot-eval, e.g.
  CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl .venv/bin/python entropy_closed.py \
    --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false --policy.n_action_steps=10 \
    --policy.device=cuda:0 --env.type=libero --env.task=libero_10 --env.task_ids='[0,1,2,3,4]' \
    --eval.batch_size=1 --eval.n_episodes=40 --seed=1000 --output_dir=<dir>
"""

import atexit
import math
import sys

import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.scripts import lerobot_eval

TOKENS = (2, 5, 10, 15)
STEPS, NEXEC = 10, 10
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
ST = {"episode": -1, "inf": None, "step": 0, "expert": None, "recs": [], "ep": [], "idx": [], "n_in_ep": 0}

_orig_eager = mg.eager_attention_forward


def _capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = ST["expert"].get(id(module)) if ST["expert"] else None
    if li is not None and ST["inf"] is not None and ST["step"] < STEPS:
        p = w[0].float()                                              # (heads, 50 queries, keys)
        valid = int((p.amax((0, 1)) > 0).sum())
        h = -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(max(valid, 2))   # (heads, 50)
        sel = torch.stack([h[:, t] for t in TOKENS] + [h[:, :NEXEC].mean(1), h.mean(1)], -1)   # (heads, 6)
        ST["inf"][ST["step"], li] = sel.cpu().numpy()
    return out, w


mg.eager_attention_forward = _capture

_orig_denoise = mp.PI05Pytorch.denoise_step


def denoise_step(self, *a, **k):
    out = _orig_denoise(self, *a, **k)
    ST["step"] += 1
    return out


_orig_sample = mp.PI05Pytorch.sample_actions


def sample_actions(self, *a, **k):
    if ST["expert"] is None:
        layers = self.paligemma_with_expert.gemma_expert.model.layers
        ST["expert"] = {id(l.self_attn): i for i, l in enumerate(layers)}
        ST["nl"], ST["nh"] = len(layers), layers[0].self_attn.config.num_attention_heads
    ST["inf"] = np.full((STEPS, ST["nl"], ST["nh"], len(TOKENS) + 2), np.nan, dtype=np.float32)
    ST["step"] = 0
    out = _orig_sample(self, *a, **k)
    ST["recs"].append(ST["inf"].astype(np.float16))
    ST["ep"].append(ST["episode"])
    ST["idx"].append(ST["n_in_ep"])
    ST["n_in_ep"] += 1
    ST["inf"] = None
    return out


_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    ST["n_in_ep"] = 0
    return _orig_reset(self, *a, **k)


mp.PI05Pytorch.denoise_step = denoise_step
mp.PI05Pytorch.sample_actions = sample_actions
mp.PI05Policy.reset = reset


@atexit.register
def dump():
    if ST["recs"]:
        np.savez_compressed(f"{OUTDIR}/entropy_inferences.npz", E=np.stack(ST["recs"]), episode=np.array(ST["ep"]),
                            index_in_episode=np.array(ST["idx"]), tokens=np.array(TOKENS))
        print(f"[entropy] saved {len(ST['recs'])} inferences over {ST['episode'] + 1} episode resets", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
