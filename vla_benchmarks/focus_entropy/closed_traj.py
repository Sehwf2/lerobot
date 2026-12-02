"""Closed loop with a given denoising time schedule that LOGS the executed trajectory (for jitter plots).

Same as closed_schedule.py (state / action reorder, Euler loop over a list of times from t = 1 noise to t = 0) and
additionally records, at every env step, the robot state the policy received (env order: base_pos 0:3, base_quat 3:7,
ee_pos (relative to base) 7:10, ee_quat 10:14, gripper qpos 14:16) and the action sent to the env (env order:
base_motion 0:4, control_mode 4, ee_pos 5:8, ee_rot 8:11, gripper 11), plus whether that step started a new chunk.
  --schedule s2_01 [1, 0.1, 0] (2 steps: 0.9 then 0.1) | uni10 (10 uniform steps) | s2_05 [1, 0.5, 0]
Output <output_dir>/traj.npz: episode, step, state (N, 16), action (N, 12), new_chunk (N,).
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g>,<other> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_traj.py --schedule s2_01 \
  --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
  --env.type=robocasa --env.task=<tasks> "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 \
  --eval.n_episodes=10 --eval.use_async_envs=false --seed=4000 --output_dir=<dir>
"""

import atexit
import os
import sys

import numpy as np
import torch

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.scripts import lerobot_eval


def _pop(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


SCHEDULES = {"s2_01": [1.0, 0.1, 0.0], "s2_05": [1.0, 0.5, 0.0], "uni10": [float(x) for x in np.linspace(1, 0, 11)]}
NAME = _pop("--schedule", "s2_01")
TIMES = SCHEDULES[NAME]
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
ST = {"episode": -1, "step": 0, "new": False, "state": None}
LOG = {"episode": [], "step": [], "state": [], "action": [], "new_chunk": []}
print(f"[traj] {NAME} {TIMES}", flush=True)


class _Pre:
    def __init__(self, pre):
        self._pre = pre

    def __call__(self, obs):
        ST["state"] = obs["observation.state"][0].detach().float().cpu().numpy().copy()     # env order
        return self._pre({**obs, "observation.state": obs["observation.state"][..., S_E2M]})

    def __getattr__(self, n):
        return getattr(self._pre, n)


class _Post:
    def __init__(self, post):
        self._post = post

    def __call__(self, a):
        out = self._post(a)[..., A_M2E]
        LOG["episode"].append(ST["episode"]); LOG["step"].append(ST["step"]); LOG["state"].append(ST["state"])
        LOG["action"].append(out[0].detach().float().cpu().numpy().copy()); LOG["new_chunk"].append(ST["new"])
        ST["new"] = False
        ST["step"] += 1
        return out

    def __getattr__(self, n):
        return getattr(self._post, n)


_orig_make = lerobot_eval.make_pre_post_processors
lerobot_eval.make_pre_post_processors = lambda *a, **k: (lambda pp: (_Pre(pp[0]), _Post(pp[1])))(_orig_make(*a, **k))


def euler_schedule(denoise_fn, noise, num_steps, **kw):   # num_steps (checkpoint default 10) is ignored
    ST["new"] = True
    x = noise
    for t, tn in zip(TIMES[:-1], TIMES[1:]):
        tt = torch.tensor(t, dtype=torch.float32, device=noise.device).expand(noise.shape[0])
        x = x + (tn - t) * denoise_fn(x, tt)
    return x


mp.euler_integrate = euler_schedule
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    ST["step"] = 0
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    if LOG["step"]:
        np.savez(os.path.join(OUTDIR, "traj.npz"), episode=np.array(LOG["episode"]), step=np.array(LOG["step"]),
                 state=np.array(LOG["state"]), action=np.array(LOG["action"]), new_chunk=np.array(LOG["new_chunk"]))
        print(f"[traj] saved {len(LOG['step'])} steps", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
