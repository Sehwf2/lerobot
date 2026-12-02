"""Closed loop with attention-guided camera masking (cam_mask.py): decide at VLM layer 4, drop one camera from layer 5 on.

lerobot-eval of pi0.5 RoboCasa (state / action reorder as the other closed loops), 2 uniform denoising steps (the
always-2-step baseline, closed_seed4000/always2), 50 actions executed per chunk.
  --mask_mode share | entropy | left | random | none     (see cam_mask.py)
Per-inference log <output_dir>/cammask_log.npz: episode, dropped camera, attention share and entropy per camera (L4).
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g>,<other> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_cammask.py --mask_mode share \
  --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
  --env.type=robocasa --env.task=<tasks> "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 \
  --eval.n_episodes=20 --eval.use_async_envs=false --seed=4000 --output_dir=<dir>
"""

import atexit
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_mask as cm  # noqa: E402
import lerobot.policies.pi05.modeling_pi05 as mp  # noqa: E402
from lerobot.scripts import lerobot_eval  # noqa: E402


def _pop(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


MODE = _pop("--mask_mode", "share")
assert MODE in ("share", "entropy", "left", "random", "none")
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
ST = {"task": "", "tok": None, "episode": -1, "installed": False, "ep_log": []}
print(f"[cammask] mode={MODE}, decide at VLM layer {cm.DECIDE_LAYER + 1}, 2 denoising steps", flush=True)


class _Pre:
    def __init__(self, pre):
        self._pre = pre
        ST["tok"] = next(s.input_tokenizer for s in pre.steps if getattr(s, "input_tokenizer", None) is not None)

    def __call__(self, obs):
        ST["task"] = obs["task"][0]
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

_orig_sample = mp.PI05Pytorch.sample_actions
_orig_euler = mp.euler_integrate


def sample_actions(self, images, img_masks, tokens, masks, *a, **k):
    if not ST["installed"]:
        class _P:                                       # cam_mask.install needs .model and .config
            pass
        p = _P()
        p.model, p.config = self, self.config
        cm.install(p, MODE, seed=1234)
        ST["installed"] = True
    cm.begin(ST["tok"], ST["task"], 256 * len(images))
    out = _orig_sample(self, images, img_masks, tokens, masks, *a, **k)
    ST["ep_log"].append(ST["episode"])
    return out


def euler_integrate(fn, noise, num_steps, **kw):     # checkpoint default is 10; the baseline here is 2
    return _orig_euler(fn, noise, 2, **kw)


mp.PI05Pytorch.sample_actions = sample_actions
mp.euler_integrate = euler_integrate
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    L = np.array(cm.S["log"]) if cm.S["log"] else np.zeros((0, 7))
    np.savez(os.path.join(OUTDIR, "cammask_log.npz"), episode=np.array(ST["ep_log"][:len(L)] if len(L) else ST["ep_log"]),
             drop=L[:, 0] if len(L) else np.array([]), share=L[:, 1:4] if len(L) else np.zeros((0, 3)),
             ent=L[:, 4:7] if len(L) else np.zeros((0, 3)))
    if len(L):
        print(f"[cammask] {len(L)} inferences, dropped camera share "
              f"{[round(float(np.mean(L[:, 0] == c)), 3) for c in range(3)]}", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
