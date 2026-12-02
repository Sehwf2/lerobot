"""Does the eval patch really change actions on the real eval path (policy.predict_action_chunk)?"""
import os, sys
os.environ.setdefault("QSCHED", "bf16*10")
sys.path.insert(0, os.path.dirname(__file__))
from pathlib import Path
import torch
import eval_quant as eq
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import close_envs, make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.policies import make_policy, make_pre_post_processors

path = "./vla_models/pi05_libero_finetuned"
pc = PreTrainedConfig.from_pretrained(path); pc.pretrained_path = Path(path); pc.device = "cuda"; pc.compile_model = False
ec = LiberoEnv(task="libero_10", task_ids=[0, 1])
policy = make_policy(cfg=pc, env_cfg=ec).eval()
pre, _ = make_pre_post_processors(policy_cfg=pc, pretrained_path=pc.pretrained_path, preprocessor_overrides={"device_processor": {"device": "cuda"}})
env_pre, _ = make_env_pre_post_processors(env_cfg=ec, policy_cfg=pc)
envs = make_env(ec, n_envs=1, use_async_envs=False)
batches = []
for g in envs.values():
    for e in g.values():
        o, _ = e.reset(seed=[0], options={NEW_ROLLOUT_OPTION: True})
        r = preprocess_observation(o); r["task"] = list(e.call("task_description")); batches.append(pre(env_pre(r)))
close_envs(envs)

def actions(sched, seed):
    eq.SCHED[:] = [k for part in sched.split(",") for k in [part.split("*")[0]] * int(part.split("*")[1])]
    eq.state.clear()
    out = []
    with torch.inference_mode():
        for b in batches:
            policy.reset(); torch.manual_seed(seed)
            out.append(policy.predict_action_chunk(b)[0, :10].float())
    for m, w in zip(eq.state["linears"], [eq.quantize(m.weight.data, "bf16") for m in eq.state["linears"]]):
        pass
    return torch.stack(out)

# restore original weights between schedules: bank always quantizes from current weights, so keep a pristine copy
pristine = None
def run(sched, seed):
    global pristine
    if pristine is None:
        actions("bf16*10", 0)
        pristine = [m.weight.data.clone() for m in eq.state["linears"]]
    for m, w in zip(eq.state["linears"], pristine):
        m.weight.data.copy_(w)
    return actions(sched, seed)

ref = run("bf16*10", 0)
print("same schedule, same seed (determinism):", (run("bf16*10", 0) - ref).abs().mean().item())
print("bf16, different seed (natural)        :", (run("bf16*10", 1) - ref).abs().mean().item())
for sc in ["t4r*10", "t3r*10", "t2r*10", "t1r*10"]:
    print(f"{sc:8s} vs bf16, same seed          : {(run(sc, 0) - ref).abs().mean().item():.4f}")
