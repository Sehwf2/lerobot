"""Per-inference 2-bit sensitivity along bf16 rollouts (no error accumulation).

The policy runs bf16 in closed loop. At every inference the same observation is also run with the 2-bit
(t2r) expert using the same noise; we log |a_2bit - a_bf16| over the 10 executed actions (normalized units).
usage: python phase_sensitivity.py <suite> <task_ids,...> <n_episodes> <out.npz>
"""

import os
import sys
from pathlib import Path

os.environ["QSCHED"] = "bf16*5,t2r*5"  # bank needs both kinds; SCHED is overridden per call below
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch

import eval_quant as eq
import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import close_envs, make_env, make_env_pre_post_processors
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.scripts.lerobot_eval import rollout
from lerobot.utils.random_utils import set_seed

suite, tasks, n_eps, out = sys.argv[1], [int(x) for x in sys.argv[2].split(",")], int(sys.argv[3]), sys.argv[4]
log = []
wrapped = mp.PI05Pytorch.sample_actions


def dual(self, *a, **k):
    if not eq.state:  # build the weight bank for both kinds before overriding SCHED
        eq.SCHED[:] = ["bf16"] * 5 + ["t2r"] * 5
        eq.setup(self)
    cuda_rng, cpu_rng = torch.cuda.get_rng_state(), torch.get_rng_state()
    eq.SCHED[:] = ["bf16"] * 10
    ref = wrapped(self, *a, **k)
    torch.cuda.set_rng_state(cuda_rng)
    torch.set_rng_state(cpu_rng)
    eq.SCHED[:] = ["t2r"] * 10
    alt = wrapped(self, *a, **k)
    eq.SCHED[:] = ["bf16"] * 10
    d = (alt[0, :, :7] - ref[0, :, :7]).abs().float()
    log.append({"exec": d[:10].mean().item(), "per_dim": d[:10].mean(0).cpu().numpy(), "chunk": ref[0, :, :7].float().cpu().numpy()})
    return ref


mp.PI05Pytorch.sample_actions = dual

path = "./vla_models/pi05_libero_finetuned"
pc = PreTrainedConfig.from_pretrained(path)
pc.pretrained_path, pc.device, pc.compile_model, pc.n_action_steps = Path(path), "cuda", False, 10
ec = LiberoEnv(task=suite, task_ids=tasks)
set_seed(1000)
policy = make_policy(cfg=pc, env_cfg=ec).eval()
pre, post = make_pre_post_processors(policy_cfg=pc, pretrained_path=pc.pretrained_path,
                                     preprocessor_overrides={"device_processor": {"device": "cuda"}})
env_pre, env_post = make_env_pre_post_processors(env_cfg=ec, policy_cfg=pc)
envs = make_env(ec, n_envs=1, use_async_envs=False)

rows = []
for task_id, env in next(iter(envs.values())).items():
    for ep in range(n_eps):
        log.clear()
        set_seed(1000 + ep)
        with torch.inference_mode():
            ret = rollout(env, policy, env_pre, env_post, pre, post, seeds=[1000 + ep])
        done = ret["done"][0].numpy()
        n = int(np.argmax(done)) + 1 if done.any() else len(done)
        acts = ret["action"][0, :n].float().numpy()
        succ = bool(ret["success"][0, :n].any())
        g = np.sign(acts[:, 6])
        tog = np.where(np.diff(g) != 0)[0] + 1
        for i, L in enumerate(log):
            s = 10 * i
            if s >= n:
                break
            nxt = tog[tog >= s]
            prv = tog[tog <= s]
            rows.append((task_id, ep, i, s, L["exec"], *L["per_dim"],
                         (nxt[0] - s) if len(nxt) else 999, (s - prv[-1]) if len(prv) else 999,
                         float(np.linalg.norm(acts[s:s + 10, :3], axis=1).mean()), float(g[s] > 0), float(succ)))
        print(f"[phase] task{task_id} ep{ep}: steps={n} success={succ} inferences={len(log)}", flush=True)
close_envs(envs)
cols = ["task", "ep", "inf", "step", "err", "e_dx", "e_dy", "e_dz", "e_droll", "e_dpitch", "e_dyaw", "e_grip",
        "to_next_toggle", "since_last_toggle", "speed", "gripper_closed", "ep_success"]
np.savez(out, data=np.array(rows, dtype=float), cols=np.array(cols))
print(f"[phase] saved {len(rows)} inferences -> {out}")
