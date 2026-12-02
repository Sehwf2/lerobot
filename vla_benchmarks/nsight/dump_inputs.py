"""Save preprocessed pi0.5 inputs from real LIBERO observations, so profiling needs no simulator.

Runs the policy's own pre-processors (tokenizer, image resize/normalize, state normalization) on the first
observation of a few LIBERO tasks and saves the resulting batches (CPU tensors) to sample_inputs.pt.
Only the processors are loaded, not the model weights.
Usage (from the lerobot repo root, LIBERO installed):
  MUJOCO_GL=egl .venv/bin/python vla_benchmarks/nsight/dump_inputs.py [model_dir] [out_file]
"""

import sys
from pathlib import Path

import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import close_envs, make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.policies import make_pre_post_processors

model_dir = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/pi05_libero_finetuned"
out_file = sys.argv[2] if len(sys.argv) > 2 else "./vla_benchmarks/nsight/sample_inputs.pt"

policy_cfg = PreTrainedConfig.from_pretrained(model_dir)
policy_cfg.pretrained_path = Path(model_dir)
policy_cfg.device = "cpu"
pre, _ = make_pre_post_processors(
    policy_cfg=policy_cfg, pretrained_path=policy_cfg.pretrained_path,
    preprocessor_overrides={"device_processor": {"device": "cpu"}},
)
batches = []
for suite, tids in [("libero_10", [0, 1, 2]), ("libero_object", [0])]:
    env_cfg = LiberoEnv(task=suite, task_ids=tids)
    env_pre, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)
    envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
    for _, group in envs.items():
        for tid, env in group.items():
            obs, _ = env.reset(seed=[0], options={NEW_ROLLOUT_OPTION: True})
            raw = preprocess_observation(obs)
            raw["task"] = list(env.call("task_description"))
            batch = pre(env_pre(dict(raw)))
            batches.append({"name": f"{suite}[{tid}]", "task": raw["task"][0],
                            "batch": {k: v.cpu() for k, v in batch.items() if isinstance(v, torch.Tensor)}})
            print(f"{suite}[{tid}]: {raw['task'][0]!r} -> " + ", ".join(f"{k}{tuple(v.shape)}" for k, v in batches[-1]["batch"].items()))
    close_envs(envs)
torch.save(batches, out_file)
print(f"saved {len(batches)} batches to {out_file}")
