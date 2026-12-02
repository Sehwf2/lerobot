"""Standalone pi0.5 inference for Nsight Systems / Nsight Compute (original bf16 model, no simulator).

Loads the policy from a local checkpoint directory and the preprocessed inputs saved by dump_inputs.py, runs
warm-up iterations, then a measured region bracketed by cudaProfilerStart/Stop with NVTX ranges:
  inference                 one predict_action_chunk call (50-action chunk)
    preprocess_images       image tensors -> model input
    embed_prefix            SigLIP vision tower (both cameras) + language/state token embedding
    vlm_prefix              PaliGemma language-model pass over the prefix tokens (builds the KV cache)
    denoise_step_<k>        action-expert step k of 10 (flow-matching Euler)
  layer ranges (--layer-nvtx): vision / vlm.L<i> / expert.L<i>, adds a small host overhead
Prints per-iteration latency (CUDA events).

Usage (from the lerobot repo root):
  .venv/bin/python vla_benchmarks/nsight/profile_pi05.py [--model DIR] [--inputs FILE] [--iters N] [--warmup N]
        [--compile] [--layer-nvtx] [--input-index I]
--compile uses the checkpoint's torch.compile setting (max-autotune; long warm-up). Default is eager.
"""

import argparse
import time
from pathlib import Path

import torch
import torch.cuda.nvtx as nvtx

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="./vla_models/pi05_libero_finetuned")
ap.add_argument("--inputs", default="./vla_benchmarks/nsight/sample_inputs.pt")
ap.add_argument("--iters", type=int, default=5)
ap.add_argument("--warmup", type=int, default=3)
ap.add_argument("--input-index", type=int, default=0)
ap.add_argument("--compile", action="store_true")
ap.add_argument("--layer-nvtx", action="store_true")
args = ap.parse_args()

cfg = PreTrainedConfig.from_pretrained(args.model)
cfg.pretrained_path = Path(args.model)
cfg.device = "cuda"
cfg.compile_model = bool(args.compile)
policy = make_policy(cfg=cfg, env_cfg=LiberoEnv(task="libero_10")).eval()
model = policy.model

# NVTX annotations (no change to the computation)
_step = {"k": 0}
_orig_denoise = mp.PI05Pytorch.denoise_step


def _denoise(self, *a, **k):
    nvtx.range_push(f"denoise_step_{_step['k']}")
    try:
        return _orig_denoise(self, *a, **k)
    finally:
        nvtx.range_pop()
        _step["k"] += 1


mp.PI05Pytorch.denoise_step = _denoise
_orig_embed = mp.PI05Pytorch.embed_prefix


def _embed(self, *a, **k):
    nvtx.range_push("embed_prefix")  # SigLIP vision tower on both cameras + language/state embedding
    try:
        return _orig_embed(self, *a, **k)
    finally:
        nvtx.range_pop()


mp.PI05Pytorch.embed_prefix = _embed
_pwe = model.paligemma_with_expert
_orig_fwd = _pwe.forward


def _fwd(*a, **k):
    emb = k.get("inputs_embeds")
    is_prefix = emb is not None and emb[0] is not None
    if is_prefix:
        nvtx.range_push("vlm_prefix")
    try:
        return _orig_fwd(*a, **k)
    finally:
        if is_prefix:
            nvtx.range_pop()


_pwe.forward = _fwd
_orig_pre = policy._preprocess_images


def _pre(*a, **k):
    nvtx.range_push("preprocess_images")
    try:
        return _orig_pre(*a, **k)
    finally:
        nvtx.range_pop()


policy._preprocess_images = _pre

if args.layer_nvtx:
    def add(mod, name):
        def pre_hook(*_):
            nvtx.range_push(name)  # hooks must return None, or they replace the module's inputs/outputs

        def post_hook(*_):
            nvtx.range_pop()

        mod.register_forward_pre_hook(pre_hook)
        mod.register_forward_hook(post_hook)

    for i, layer in enumerate(_pwe.gemma_expert.model.layers):
        add(layer, f"expert.L{i}")
    lm = _pwe.paligemma.model.language_model
    for i, layer in enumerate(lm.layers):
        add(layer, f"vlm.L{i}")
    add(_pwe.paligemma.model.vision_tower, "vision")

data = torch.load(args.inputs)
item = data[args.input_index]
batch = {k: v.to("cuda") for k, v in item["batch"].items()}
print(f"input: {item['name']} {item['task']!r}")
print("model params (B):", sum(p.numel() for p in model.parameters()) / 1e9, "| dtype:", next(model.parameters()).dtype)


def once():
    _step["k"] = 0
    policy.reset()
    with torch.inference_mode():
        nvtx.range_push("inference")
        out = policy.predict_action_chunk(batch)
        nvtx.range_pop()
    return out


t0 = time.time()
for _ in range(args.warmup):
    once()
torch.cuda.synchronize()
print(f"warm-up {args.warmup} iters: {time.time() - t0:.1f}s")

torch.cuda.profiler.start()
times = []
for _ in range(args.iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    out = once()
    e.record()
    torch.cuda.synchronize()
    times.append(s.elapsed_time(e))
torch.cuda.profiler.stop()
print("action chunk:", tuple(out.shape))
print("latency ms per inference:", " ".join(f"{t:.1f}" for t in times), f"| median {sorted(times)[len(times) // 2]:.1f}")
