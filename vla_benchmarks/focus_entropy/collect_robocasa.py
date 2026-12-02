"""lerobot-eval of pi0.5 on RoboCasa (unmodified policy and env) that saves the raw observation at every policy
inference, for offline attention-entropy experiments (stage 1 of the "VLM focus" study).

Saved per inference (before the policy preprocessor, i.e. after the env preprocessor): every camera as uint8 HWC,
observation.state, the task string, episode index (order of PI05Policy.reset calls; lerobot-eval resets once before
the first rollout too, so episode ids are mapped by order of appearance), step index within the episode.
Success per episode comes from <output_dir>/eval_info.json written by lerobot-eval.
Output <output_dir>/frames.npz
usage (RoboCasa venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/collect_robocasa.py --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa \
    --policy.device=cuda --env.type=robocasa --env.task=atomic_seen --eval.batch_size=1 --eval.n_episodes=5 \
    --eval.use_async_envs=false --seed=1000 --output_dir=eval_logs/focus_entropy/robocasa_collect
"""

import atexit
import sys

import numpy as np
import torch

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.scripts import lerobot_eval

OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
# --reorder: the pi05_robocasa checkpoint (pepijn223/pi05_robocasa_full_mean) was trained with state / action dims in a
# different order than lerobot's RoboCasa env (= RoboCasa's PandaOmron_modality.json). Inferred from its normalizer
# stats: state = ee_pos(3) ee_quat(4) base_pos(3) base_quat(4) gripper(2); action = ee_pos(3) ee_rot(3) gripper(1)
# base_motion(4) control_mode(1). The env uses base first. --reorder permutes state into the model's order before
# the policy preprocessor and the policy's action back into the env's order after the postprocessor (model and env
# code untouched). Saved frames keep the env's state order.
REORDER = "--reorder" in sys.argv
if REORDER:
    sys.argv.remove("--reorder")
STATE_ENV_TO_MODEL = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
ACTION_MODEL_TO_ENV = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
ST = {"last": None, "episode": -1, "step": 0, "rows": []}

_orig_make = lerobot_eval.make_pre_post_processors


class _PreSpy:
    """Proxy of the policy preprocessor that remembers the last raw observation (all other attributes pass through)."""

    def __init__(self, pre):
        self._pre = pre

    def __call__(self, obs):
        ST["last"] = obs
        ST["step"] += 1
        if REORDER:
            obs = {**obs, "observation.state": obs["observation.state"][..., STATE_ENV_TO_MODEL]}
        return self._pre(obs)

    def __getattr__(self, name):
        return getattr(self._pre, name)


class _PostReorder:
    def __init__(self, post):
        self._post = post

    def __call__(self, action):
        out = self._post(action)
        return out[..., ACTION_MODEL_TO_ENV] if REORDER else out

    def __getattr__(self, name):
        return getattr(self._post, name)


def make_pre_post_processors(*a, **k):
    pre, post = _orig_make(*a, **k)
    return _PreSpy(pre), _PostReorder(post)


lerobot_eval.make_pre_post_processors = make_pre_post_processors

_orig_sample = mp.PI05Pytorch.sample_actions


def sample_actions(self, *a, **k):
    o = ST["last"]
    row = {"episode": ST["episode"], "step": ST["step"] - 1, "task": o["task"][0]}
    for key, v in o.items():
        if key.startswith("observation.images."):
            x = v[0].detach().float().cpu()
            if x.shape[0] in (1, 3):                                   # CHW -> HWC
                x = x.permute(1, 2, 0)
            row[key] = (x.clamp(0, 1) * 255).round().to(torch.uint8).numpy() if x.max() <= 1.0 else x.to(torch.uint8).numpy()
        elif key == "observation.state":
            row[key] = v[0].detach().float().cpu().numpy()
    ST["rows"].append(row)
    return _orig_sample(self, *a, **k)


mp.PI05Pytorch.sample_actions = sample_actions
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    ST["step"] = 0
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    rows = ST["rows"]
    if not rows:
        return
    keys = [k for k in rows[0] if k.startswith("observation.")]
    np.savez_compressed(f"{OUTDIR}/frames.npz", episode=np.array([r["episode"] for r in rows]),
                        step=np.array([r["step"] for r in rows]), task=np.array([r["task"] for r in rows]),
                        **{k.replace("observation.", "").replace("images.", "img_"): np.stack([r[k] for r in rows]) for k in keys})
    print(f"[collect] saved {len(rows)} inference frames over {ST['episode'] + 1} resets -> {OUTDIR}/frames.npz", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
