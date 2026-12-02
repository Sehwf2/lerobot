"""Record one LIBERO episode (frames + executed 7-D actions) with a quantization schedule.

usage: QSCHED="t2r*10" python record_multi.py <suite> <task_ids,...> <seed> <n_episodes> <out_prefix>
"""

import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval_quant  # noqa: F401  (patches pi0.5 sampling with the QSCHED schedule)

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.random_utils import set_seed

suite, task_list, seed0, n_eps, prefix = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
path = "./vla_models/pi05_libero_finetuned"
pc = PreTrainedConfig.from_pretrained(path)
pc.pretrained_path, pc.device, pc.compile_model, pc.n_action_steps = Path(path), "cuda", False, 10
ec = LiberoEnv(task=suite, task_ids=task_list)
set_seed(seed0)
policy = make_policy(cfg=pc, env_cfg=ec).eval()
pre, post = make_pre_post_processors(
    policy_cfg=pc, pretrained_path=pc.pretrained_path,
    preprocessor_overrides={"device_processor": {"device": "cuda"}},
)
env_pre, env_post = make_env_pre_post_processors(env_cfg=ec, policy_cfg=pc)
envs = make_env(ec, n_envs=1, use_async_envs=False)
for task_id, env in next(iter(envs.values())).items():
    task = env.call("task_description")[0]
    for ep in range(n_eps):
        frames = []

        def grab(e):
            frames.append(e.envs[0].render() if hasattr(e, "envs") else e.call("render")[0])

        seed = seed0 + ep
        set_seed(seed)
        with torch.inference_mode():
            ret = rollout(env, policy, env_pre, env_post, pre, post, seeds=[seed], render_callback=grab)
        done = ret["done"][0].numpy()
        n = int(np.argmax(done)) + 1 if done.any() else len(done)
        success = bool(ret["success"][0, :n].any())
        out = f"{prefix}_task{task_id}_ep{ep}.npz"
        np.savez_compressed(
            out, frames=np.stack(frames[: n + 1]), actions=ret["action"][0, :n].float().numpy(),
            success=success, task=task, sched=os.environ["QSCHED"], suite=suite, task_id=task_id, seed=seed,
        )
        print(f"[record] {os.environ['QSCHED']} {suite}[{task_id}] ep{ep} seed={seed}: steps={n} success={success} -> {out}", flush=True)
close_envs(envs)
