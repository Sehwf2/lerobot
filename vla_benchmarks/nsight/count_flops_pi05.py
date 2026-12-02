"""pi0.5 stage별 FLOP 수 세기 (torch.utils.flop_counter.FlopCounterMode)

nsys는 FLOP을 모르므로, roofline의 연산 강도(FLOP/Byte)를 구하기 위해 PyTorch가 실행하는
matmul / conv / attention 연산의 FLOP을 이론식으로 합산한다 (elementwise 연산은 제외 → 약간 과소).
stage 구분은 profile_pi05.py와 같다: embed_prefix / vlm_prefix / denoise_step (×10)

Usage (lerobot repo root):
  .venv/bin/python vla_benchmarks/nsight/count_flops_pi05.py
"""

from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.flop_counter import FlopCounterMode

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs.configs import LiberoEnv
from lerobot.policies import make_policy

MODEL = "./vla_models/pi05_libero_finetuned"
INPUTS = "./vla_benchmarks/nsight/sample_inputs.pt"

cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = "cuda"
cfg.compile_model = False
policy = make_policy(cfg=cfg, env_cfg=LiberoEnv(task="libero_10")).eval()
model = policy.model

flops = defaultdict(int)
calls = defaultdict(int)


def counted(stage, fn):
    def wrapper(*a, **k):
        with FlopCounterMode(display=False) as fc:
            out = fn(*a, **k)
        flops[stage] += fc.get_total_flops()
        calls[stage] += 1
        return out
    return wrapper


_orig_embed, _orig_denoise = mp.PI05Pytorch.embed_prefix, mp.PI05Pytorch.denoise_step
mp.PI05Pytorch.embed_prefix = lambda self, *a, **k: counted("embed_prefix", _orig_embed)(self, *a, **k)
mp.PI05Pytorch.denoise_step = lambda self, *a, **k: counted("denoise", _orig_denoise)(self, *a, **k)

_pwe = model.paligemma_with_expert
_orig_fwd = _pwe.forward


def _fwd(*a, **k):
    emb = k.get("inputs_embeds")
    if emb is not None and emb[0] is not None:  # prefix pass (KV cache 생성)
        return counted("vlm_prefix", _orig_fwd)(*a, **k)
    return _orig_fwd(*a, **k)


_pwe.forward = _fwd

item = torch.load(INPUTS)[0]
batch = {k: v.to("cuda") for k, v in item["batch"].items()}
policy.reset()
with torch.inference_mode():
    policy.predict_action_chunk(batch)

print(f"{'stage':14s} {'calls':>5s} {'GFLOP (합계)':>14s} {'GFLOP / call':>14s}")
for s in ["embed_prefix", "vlm_prefix", "denoise"]:
    print(f"{s:14s} {calls[s]:5d} {flops[s] / 1e9:14.1f} {flops[s] / calls[s] / 1e9:14.1f}")
print(f"{'total':14s} {'':5s} {sum(flops.values()) / 1e9:14.1f}")
