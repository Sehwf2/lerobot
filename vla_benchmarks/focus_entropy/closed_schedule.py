"""Closed loop with a fixed non-uniform denoising time schedule at every inference (RoboCasa, pi0.5 RoboCasa).

lerobot-eval with the state / action reorder (as closed_grasp.py) and the Euler loop replaced by a list of times from
t = 1 (noise) to t = 0 (actions): x <- x + (t_next - t) * v(x, t). Everything else (50 actions executed per chunk,
noise sampling, env) is unchanged. Offline (exp_schedule_compare.py): 1step is the smoothest and nearly independent of
the noise, j09 slightly smoother than 2step at the same cost.
  --schedule 1step [1, 0] | j09 [1, .9, 0] | 2step [1, .5, 0] | fine3 [1, .9, .8, .7, 0] | uni10
Per-inference count printed at exit.
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_schedule.py --schedule 1step \
  --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
  --env.type=robocasa --env.task=<tasks> "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 \
  --eval.n_episodes=20 --eval.use_async_envs=false --seed=4000 --output_dir=<dir>
"""

import atexit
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


SCHEDULES = {"1step": [1.0, 0.0], "j09": [1.0, 0.9, 0.0], "2step": [1.0, 0.5, 0.0], "fine3": [1.0, 0.9, 0.8, 0.7, 0.0],
             "uni10": [float(x) for x in np.linspace(1, 0, 11)]}
NAME = _pop("--schedule", "1step")
TIMES = SCHEDULES[NAME]
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
N = {"inferences": 0}
print(f"[schedule] {NAME} {TIMES}", flush=True)


class _Pre:
    def __init__(self, pre):
        self._pre = pre

    def __call__(self, obs):
        return self._pre({**obs, "observation.state": obs["observation.state"][..., S_E2M]})

    def __getattr__(self, n):
        return getattr(self._pre, n)


class _Post:
    def __init__(self, post):
        self._post = post

    def __call__(self, a):
        return self._post(a)[..., A_M2E]

    def __getattr__(self, n):
        return getattr(self._post, n)


_orig_make = lerobot_eval.make_pre_post_processors
lerobot_eval.make_pre_post_processors = lambda *a, **k: (lambda pp: (_Pre(pp[0]), _Post(pp[1])))(_orig_make(*a, **k))


def euler_schedule(denoise_fn, noise, num_steps, **kw):   # num_steps (checkpoint default 10) is ignored
    N["inferences"] += 1
    x = noise
    for t, tn in zip(TIMES[:-1], TIMES[1:]):
        tt = torch.tensor(t, dtype=torch.float32, device=noise.device).expand(noise.shape[0])
        x = x + (tn - t) * denoise_fn(x, tt)
    return x


mp.euler_integrate = euler_schedule
atexit.register(lambda: print(f"[schedule] {NAME}: {N['inferences']} inferences", flush=True))

if __name__ == "__main__":
    lerobot_eval.main()
