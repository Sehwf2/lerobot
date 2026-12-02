"""Closed loop: change the denoising step count by the attention-entropy risk score, in both directions.

Reuses closed_focus.py unchanged (imported in its always2 mode: state / action reorder, VLM attention capture, frozen
risk score and per-inference log) and only replaces the step count it hands to the Euler loop:
  --rs_mode low10    risk <= 30th percentile of the training pair scores (0.5763) -> 10 steps, else 2
            high10   risk >= 70th percentile (1.4933, = closed_focus adaptive) -> 10 steps, else 2
            high1    risk >= 70th percentile -> 1 step, else 2
            rand10   10 steps with probability 0.3, else 2        (budget-matched controls)
            rand1    1 step with probability 0.3, else 2
            base     always 2 steps
  The first inference of an episode (no previous inference, no risk) uses 2 steps in every mode (closed_focus
  adaptive used 10 there, so high10 here differs from it only in that).
Both percentiles come from the same 2037 consecutive-inference pairs of robocasa_atomic_seen + robocasa_mixed20 that
produced focus_risk_threshold.json (reproduced exactly). Log: <output_dir>/focus_log.npz (steps = steps actually used).
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g>,<other> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_risk_steps.py --rs_mode low10 \
  --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
  --env.type=robocasa --env.task=<tasks> "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 \
  --eval.n_episodes=20 --eval.use_async_envs=false --seed=4000 --output_dir=<dir>
"""

import os
import sys

import numpy as np


def _pop(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


RS = _pop("--rs_mode", "base")
assert RS in ("low10", "high10", "high1", "rand10", "rand1", "base")
sys.argv += ["--focus_mode", "always2"]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import closed_focus as cf  # noqa: E402  (patches lerobot_eval / pi0.5 at import)

THR_HI, THR_LO, BUDGET = 1.4932723390280709, 0.5762548334811679, 0.3
RNG = np.random.default_rng(54321)
_uniform_euler = cf._orig_euler
print(f"[risk_steps] mode={RS} thr_hi={THR_HI:.4f} thr_lo={THR_LO:.4f}", flush=True)


def choose_euler(fn, noise, steps, **kw):   # called by closed_focus.euler_integrate after it logged the risk
    L = cf.ST["log"]
    r = L["risk"][-1]
    s = 2
    if not np.isnan(r):
        if RS == "low10" and r <= THR_LO:
            s = 10
        elif RS == "high10" and r >= THR_HI:
            s = 10
        elif RS == "high1" and r >= THR_HI:
            s = 1
        elif RS in ("rand10", "rand1") and RNG.random() < BUDGET:
            s = 10 if RS == "rand10" else 1
    L["steps"][-1] = s
    return _uniform_euler(fn, noise, s, **kw)


cf._orig_euler = choose_euler

if __name__ == "__main__":
    cf.lerobot_eval.main()
