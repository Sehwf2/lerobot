"""Step-wise weight precision for the pi0.5 action expert (fake quantization), offline action deviation.

Quantized: expert linear layers (q/k/v/o, gate/up/down). Kept bf16: adaRMS dense (precomputable), VLM.
Variants (per-output-channel symmetric):
  int8      : RTN int8
  t4        : top 4 bits of int8 (arithmetic shift) = what a bit-plane reader gets from the high plane
  t4r       : t4 + half-LSB offset (low nibble fixed to 1000b) -> unbiased, still high-plane only
  rtn4      : proper RTN int4 per channel
  rtn4g     : RTN int4, group size 128 (stronger int4 baseline; GPTQ/AWQ would be stronger still)
"""

import sys
from pathlib import Path

import torch

sys.argv += [] if len(sys.argv) > 1 else ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
linears = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
           if n.split(".")[-1] in TARGETS]
print(f"quantized expert linears: {len(linears)}, params {sum(m.weight.numel() for m in linears) / 1e6:.1f} M")


def variants(w):
    w = w.float()
    s8 = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    q8 = torch.clamp(torch.round(w / s8), -128, 127)
    h = torch.floor(q8 / 16)
    s4 = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 7
    out, inp = w.shape
    wg = w.view(out, inp // 128, 128)
    sg = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
    return {
        "bf16": w,
        "int8": q8 * s8,
        "t4": h * 16 * s8,
        "t4r": (h * 16 + 8) * s8,
        "rtn4": torch.clamp(torch.round(w / s4), -8, 7) * s4,
        "rtn4g": (torch.clamp(torch.round(wg / sg), -8, 7) * sg).view(out, inp),
        "t3r": (torch.floor(q8 / 32) * 32 + 16) * s8,
        "t2r": (torch.floor(q8 / 64) * 64 + 32) * s8,
        "rtn3g": (torch.clamp(torch.round(wg / (sg * 7 / 3)), -4, 3) * (sg * 7 / 3)).view(out, inp),
        "rtn2g": (torch.clamp(torch.round(wg / (sg * 7)), -2, 1) * (sg * 7)).view(out, inp),
    }


bank = {}
for i, m in enumerate(linears):
    for k, v in variants(m.weight.data).items():
        bank.setdefault(k, []).append(v.to(m.weight.dtype))
current = [None]


def use(kind):
    if current[0] != kind:
        for m, w in zip(linears, bank[kind]):
            m.weight.data.copy_(w)
        current[0] = kind


@torch.no_grad()
def run_sched(pad, pkv, noise, sched):
    dt = -1.0 / STEPS
    x = noise.clone()
    for s in range(STEPS):
        use(sched[s])
        v, _ = expert_step(pad, pkv, x, 1.0 + s * dt, 0)
        x = x + dt * v
    return x


def S(early, late, k):
    return [early] * k + [late] * (STEPS - k)


schedules = {"int8 all": S("int8", "int8", 0)}
for kind in ["t4r", "rtn4g", "t3r", "rtn3g", "t2r", "rtn2g"]:
    schedules[f"{kind} all"] = S(kind, kind, 10)
for kind in ["t3r", "t2r"]:
    for k in [2, 4, 6, 8]:
        schedules[f"{kind} steps1-{k} + int8"] = S(kind, "int8", k)
for k in [4, 6, 8]:
    schedules[f"t2r 1-{k} + t4r rest"] = S("t2r", "t4r", k)

H, D, SEEDS = 10, 7, 4  # executed actions (n_action_steps=10 in eval), real action dims
err = {k: [] for k in schedules}
nat = []
for name, raw in observations:
    batch = pre(env_pre(dict(raw)))
    with torch.inference_mode():
        pad, pkv = prefix(batch)
        refs = []
        for sd in range(SEEDS):
            n = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(sd))
            ref = run_sched(pad, pkv, n, ["bf16"] * STEPS)
            refs.append(ref)
            for k, sc in schedules.items():
                a = run_sched(pad, pkv, n, sc)
                err[k].append((a[0, :H, :D] - ref[0, :H, :D]).abs().mean().item())
        nat += [(refs[i][0, :H, :D] - refs[j][0, :H, :D]).abs().mean().item()
                for i in range(SEEDS) for j in range(i + 1, SEEDS)]
use("bf16")


def bits(sc):
    return sum({"int8": 8, "t4": 4, "t4r": 4, "rtn4": 4, "rtn4g": 4, "bf16": 16, "t3r": 3, "t2r": 2, "rtn3g": 3, "rtn2g": 2}[v] for v in sc) / STEPS


print(f"\nobservations {len(observations)} x seeds {SEEDS}; error = mean |a - a_bf16| over first {H} actions (normalized units)")
print(f"natural seed-to-seed variation (bf16): {sum(nat) / len(nat):.4f}\n")
print(f"{'schedule':28s} {'avg bits':>8s} {'traffic vs int8':>15s} {'mean err':>9s} {'p90 err':>8s}")
for k, sc in schedules.items():
    e = sorted(err[k])
    print(f"{k:28s} {bits(sc):8.1f} {100 * bits(sc) / 8:14.0f}% {sum(e) / len(e):9.4f} {e[int(0.9 * (len(e) - 1))]:8.4f}")
