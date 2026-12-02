"""Record bf16 pi0.5 closed-loop rollouts for the action-aware precision study.

At every action-chunk boundary (n_action_steps = 10) saves the preprocessed policy input (CPU, fp16 images) and,
once executed, the 10 environment actions of that chunk plus the robot state, so ADP-style trajectory signals
(windowed end-effector displacement) can be computed and the same inputs re-run offline with quantized weights.
Episodes: libero_10 tasks 0-9 and libero_spatial/object/goal tasks 0-2, one episode each, seed 2000 (the
closed-loop evaluation uses seeds 1000+).
Usage: record_rollouts.py <out.pt>
"""

import sys
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import close_envs, make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION

OUT = sys.argv[1] if len(sys.argv) > 1 else "eval_logs/quant13/rollouts_bf16.pt"
MODEL = "./vla_models/pi05_libero_finetuned"
CHUNK = 10
cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = "cuda"
cfg.compile_model = False
cfg.n_action_steps = CHUNK
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=cfg.pretrained_path,
                                     preprocessor_overrides={"device_processor": {"device": "cuda"}})
samples, episodes = [], []
policy = None
for suite, tids in [("libero_10", list(range(10))), ("libero_spatial", [0, 1, 2]), ("libero_object", [0, 1, 2]), ("libero_goal", [0, 1, 2])]:
    env_cfg = LiberoEnv(task=suite, task_ids=tids)
    if policy is None:
        policy = make_policy(cfg=cfg, env_cfg=env_cfg).eval()
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    for _, group in envs.items():
        for tid, env in group.items():
            policy.reset(); pre.reset(); post.reset()
            obs, _ = env.reset(seed=[2000], options={NEW_ROLLOUT_OPTION: True})
            max_steps = env.call("_max_episode_steps")[0]
            task = list(env.call("task_description"))
            ep, cur, success = len(episodes), None, False
            for step in range(max_steps):
                o = preprocess_observation(obs)
                o["task"] = task
                o = pre(env_pre(o))
                if step % CHUNK == 0:
                    cur = {"episode": ep, "suite": suite, "task_id": tid, "step": step,
                           "batch": {k: (v.half() if v.is_floating_point() and v.ndim >= 4 else v).cpu()
                                     for k, v in o.items() if isinstance(v, torch.Tensor)},
                           "actions": [], "state": o["observation.state"].float().cpu().numpy()[0]}
                    samples.append(cur)
                with torch.inference_mode():
                    a = policy.select_action(o)
                a = post(a)
                a = env_post({ACTION: a})[ACTION].cpu().numpy()
                cur["actions"].append(a[0].copy())
                obs, rew, term, trunc, info = env.step(a)
                fi = info.get("final_info")
                if fi is not None and isinstance(fi, dict) and np.any(fi.get("is_success", False)):
                    success = True
                if term[0] or trunc[0]:
                    break
            episodes.append({"suite": suite, "task_id": tid, "steps": step + 1, "success": bool(success or term[0])})
            print(f"{suite}[{tid}] steps={step + 1} success={episodes[-1]['success']} samples={len(samples)}", flush=True)
    close_envs(envs)
for s in samples:
    s["actions"] = np.stack(s["actions"])
torch.save({"samples": samples, "episodes": episodes, "chunk": CHUNK}, OUT)
print(f"saved {len(samples)} chunk samples from {len(episodes)} episodes to {OUT}", flush=True)
