"""Experiment 3: intervene only on grasp chunks (closed loop, RoboCasa, pi0.5 RoboCasa with state / action reorder).

Every inference first makes a 2-step draft chunk (the best baseline: 2 steps, 50 actions executed per chunk). If the
draft's gripper command switches from open (<= 0) to close (> 0) inside the chunk (physical, post-unnormalization
sign), the chunk is a grasp chunk and --grasp_mode decides what is executed instead:
  none   the draft as is (= baseline)
  slow   the draft with ee / base motion halved and every action repeated twice (same path, twice the time)
  avg4   the mean of 4 two-step chunks from independent noises (the draft + 3 more; smooths jitter and sampling luck)
  ten    a 10-step chunk from the draft's noise (experiment 2: 10-step chunks are ~1.8x jerkier than 2-step ones)
Actions are in the model's normalized space (MEAN_STD); slow converts to physical units with the postprocessor's
action mean / std, halves the motion dims and converts back. Model action order: ee_pos 0:3, ee_rot 3:6, gripper 6,
base_motion 7:11 (last = torso), control_mode 11.
Per-inference log <output_dir>/grasp_log.npz: episode, step, grasp (bool), executed length.
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_grasp.py --grasp_mode slow \
  --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
  --env.type=robocasa --env.task=<tasks> "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 \
  --eval.n_episodes=20 --eval.use_async_envs=false --seed=4000 --output_dir=<dir>
"""

import atexit
import os
import sys
from collections import deque

import numpy as np
import torch
from safetensors.numpy import load_file

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.scripts import lerobot_eval


def _pop(name, default, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


MODE = _pop("--grasp_mode", "none")
assert MODE in ("none", "slow", "avg4", "ten")
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
MODEL = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--policy.path=")))
ST_ = load_file(os.path.join(MODEL, "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
AMEAN, ASTD = ST_["action.mean"], ST_["action.std"]
MOTION = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10]                    # model-order dims halved by "slow"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
LOG = {"episode": [], "step": [], "grasp": [], "n_exec": []}
ST = {"episode": -1, "step": 0}
print(f"[grasp] mode={MODE}", flush=True)


class _Pre:
    def __init__(self, pre):
        self._pre = pre

    def __call__(self, obs):
        ST["step"] += 1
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


def is_grasp(chunk):
    g = chunk[0, :, 6].float().cpu().numpy() * ASTD[6] + AMEAN[6]          # physical gripper command
    return bool(np.any((g[1:] > 0) & (g[:-1] <= 0)))


def slow(chunk):
    c = chunk[0].float().cpu().numpy()
    c2 = c.copy()
    for d in MOTION:
        if ASTD[d] > 0:                                     # the torso dim has std 0 (always 0): left unchanged
            c2[:, d] = (0.5 * (c[:, d] * ASTD[d] + AMEAN[d]) - AMEAN[d]) / ASTD[d]
    return torch.from_numpy(np.repeat(c2, 2, axis=0)).to(chunk.device, chunk.dtype)[None]


_orig_noise = mp.PI05Pytorch.sample_noise


def select_action(self, batch):
    if not isinstance(self._action_queue, deque) or self._action_queue.maxlen != 400:
        self._action_queue = deque(self._action_queue, maxlen=400)
    if len(self._action_queue) == 0:
        n = self.config.n_action_steps
        noise = _orig_noise(self.model, (1, self.config.chunk_size, self.config.max_action_dim), batch["observation.state"].device)
        self.model.sample_noise = lambda shape, device: noise
        draft = self.predict_action_chunk(batch, num_steps=2)[:, :n]
        g = is_grasp(draft)
        out = draft
        if g and MODE == "slow":
            out = slow(draft)
        elif g and MODE == "avg4":
            cs = [draft]
            for _ in range(3):
                self.model.sample_noise = lambda shape, device: _orig_noise(self.model, shape, device)
                cs.append(self.predict_action_chunk(batch, num_steps=2)[:, :n])
            out = torch.stack(cs).mean(0)
        elif g and MODE == "ten":
            self.model.sample_noise = lambda shape, device: noise
            out = self.predict_action_chunk(batch, num_steps=10)[:, :n]
        del self.model.sample_noise                                          # back to the class method
        self._action_queue.extend(out.transpose(0, 1))
        LOG["episode"].append(ST["episode"]); LOG["step"].append(ST["step"] - 1)
        LOG["grasp"].append(g); LOG["n_exec"].append(int(out.shape[1]))
    return self._action_queue.popleft()


mp.PI05Policy.select_action = select_action
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    ST["step"] = 0
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    if LOG["grasp"]:
        np.savez(os.path.join(OUTDIR, "grasp_log.npz"), **{k: np.array(v) for k, v in LOG.items()})
        g = np.array(LOG["grasp"])
        print(f"[grasp] {len(g)} inferences, grasp chunks {g.sum()} ({g.mean():.1%})", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
