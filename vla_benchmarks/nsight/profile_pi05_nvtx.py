"""pi0.5 inference for Nsight Systems, using a copy of the model code with NVTX ranges written into it.

modeling_pi05_nvtx.py (next to this file) is a copy of lerobot's modeling_pi05.py with NVTX ranges added
inside sample_actions(). This script loads that copy in place of the original, so the lerobot source tree
stays untouched. NVTX ranges on the timeline:
  infer_<i>                 one predict_action_chunk call (50-action chunk), i = measured iteration
    embed_prefix            SigLIP vision tower (both cameras) + language/state token embedding
    prefix_forward          PaliGemma language model over the prefix tokens (builds the KV cache)
    denoise_<k>             action-expert Euler step k (k = 0..9)

Usage (from the lerobot repo root):
  nsys profile -t cuda,nvtx,osrt,cublas,cudnn --cuda-memory-usage=true --gpu-metrics-devices=all \
    --capture-range=cudaProfilerApi --capture-range-end=stop -o pi05_infer --force-overwrite=true \
    .venv/bin/python vla_benchmarks/nsight/profile_pi05_nvtx.py [--iters 5] [--warmup 3]
"""

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import torch
import torch.cuda.nvtx as nvtx  # (1) NVTX API: names ranges on the Nsight timeline

import lerobot.policies  # noqa: F401  (imports the original modeling_pi05 first)
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="./vla_models/pi05_libero_finetuned")
ap.add_argument("--inputs", default="./vla_benchmarks/nsight/sample_inputs.pt")
ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--input-index", type=int, default=0)
args = ap.parse_args()

# Swap in the NVTX copy of the model code. make_policy() looks the module up by its name in sys.modules,
# so registering the copy under the original name makes lerobot build the policy from the copy.
ORIG = "lerobot.policies.pi05.modeling_pi05"
spec = importlib.util.spec_from_file_location(
    "lerobot.policies.pi05.modeling_pi05_nvtx",  # package lerobot.policies.pi05 -> relative imports work
    Path(__file__).with_name("modeling_pi05_nvtx.py"),
)
mp_nvtx = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mp_nvtx)
sys.modules[ORIG] = mp_nvtx

cfg = PreTrainedConfig.from_pretrained(args.model)
cfg.pretrained_path = Path(args.model)
cfg.device = "cuda"
cfg.compile_model = False  # eager, so the timeline shows the individual kernels
policy = make_policy(cfg=cfg, env_cfg=LiberoEnv(task="libero_10")).eval()
assert type(policy).__module__ == mp_nvtx.__name__, f"policy built from {type(policy).__module__}, not the copy"
print("model code:", mp_nvtx.__file__)

data = torch.load(args.inputs)
item = data[args.input_index]
batch = {k: v.to("cuda") for k, v in item["batch"].items()}
print(f"input: {item['name']} {item['task']!r}")


def infer():
    # LeRobot: select_action() only pops from an action queue; predict_action_chunk() runs the model.
    policy.reset()
    with torch.inference_mode():
        return policy.predict_action_chunk(batch)


t0 = time.time()
for _ in range(args.warmup):  # warm-up: CUDA context, cuBLAS heuristics, allocator
    infer()
torch.cuda.synchronize()  # (2) wait for warm-up kernels to finish before measuring
print(f"warm-up {args.warmup} iters: {time.time() - t0:.1f}s")

torch.cuda.profiler.start()  # (3) capture starts here (nsys --capture-range=cudaProfilerApi)
times = []
for i in range(args.iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    nvtx.range_push(f"infer_{i}")  # (4) one inference = one NVTX range
    out = infer()
    nvtx.range_pop()
    e.record()
    torch.cuda.synchronize()
    times.append(s.elapsed_time(e))
torch.cuda.profiler.stop()  # (3) capture ends here

print("action chunk:", tuple(out.shape))
print("latency ms per inference:", " ".join(f"{t:.1f}" for t in times), f"| median {sorted(times)[len(times) // 2]:.1f}")
