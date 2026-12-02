"""Stage 1 of the full-model study: sensitivity of the pi0.5 backbone (SigLIP vision tower + PaliGemma Gemma-2B)
to nested per-channel BCQ weight quantization (L6 alpha rule, as bcq_objectives B_p6), action expert kept bf16.

Quantized: every nn.Linear in the vision tower (q/k/v/out, fc1/fc2), the multimodal projector and the Gemma
language-model layers (q/k/v/o, gate/up/down). Not quantized: embeddings, patch conv, norms, lm_head (unused).
Offline action error vs bf16 on the 12 evaluation observations x 4 seeds; configs: vision only, VLM only, both,
at 4/3/2 bits, plus both at 4 bits combined with the action-expert r1.75 schedule 2222222224.
Usage: backbone_quant.py
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import bcq_objectives as bo  # noqa: E402
from rbcq import rbcq  # noqa: E402

sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

pg = model.paligemma_with_expert.paligemma
vision = [m for m in pg.model.vision_tower.modules() if isinstance(m, torch.nn.Linear)] + \
         [m for m in pg.model.multi_modal_projector.modules() if isinstance(m, torch.nn.Linear)]
vlm = [m for m in pg.model.language_model.modules() if isinstance(m, torch.nn.Linear)]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
expert = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
print(f"vision linears {len(vision)} ({sum(m.weight.numel() for m in vision) / 1e9:.3f}B, dtype {vision[0].weight.dtype}), "
      f"vlm linears {len(vlm)} ({sum(m.weight.numel() for m in vlm) / 1e9:.3f}B), expert {len(expert)}", flush=True)
ORIG = {id(m): m.weight.data.detach().cpu().clone() for m in vision + vlm + expert}


@torch.no_grad()
def quantized(mods, width):
    """{id: quantized weight (cpu)} for the given width, L6 rule, per output channel; row-chunked."""
    out = {}
    for m in mods:
        w = m.weight.data.float()
        rows = []
        for i in range(0, w.shape[0], 2048):
            rows.append(bo.fit(w[i : i + 2048], "B_p6")[width])
        out[id(m)] = torch.cat(rows).to(m.weight.dtype).cpu()
    return out


def load(mods, table):
    with torch.no_grad():
        for m in mods:
            m.weight.data.copy_((table.get(id(m), ORIG[id(m)]) if table is not None else ORIG[id(m)]).to(m.weight.device))


DT = -1.0 / STEPS
SEEDS, H, D = 4, 10, 7
expert_bank = None


def finals(expert_sched=None):
    res = []
    with torch.inference_mode():
        for _, raw in observations:
            pad, pkv = prefix(pre(env_pre(dict(raw))))
            for s in range(SEEDS):
                x = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s))
                for k in range(STEPS):
                    if expert_sched is not None:
                        for m, w in zip(expert, expert_bank[expert_sched[k]]):
                            m.weight.data.copy_(w)
                    v, _ = expert_step(pad, pkv, x, 1.0 + k * DT, 0)
                    x = x + DT * v
                res.append(x[0, :H, :D])
    if expert_sched is not None:
        load(expert, None)
    return torch.stack(res)


ref = finals()
results = {}
cache = {}
for part, mods in [("vision", vision), ("vlm", vlm)]:
    for b in (4, 3, 2):
        cache[(part, b)] = quantized(mods, b)
        print(f"quantized {part} {b}bit", flush=True)
for name, parts in [("vision", ["vision"]), ("vlm", ["vlm"]), ("both", ["vision", "vlm"])]:
    for b in (4, 3, 2):
        table = {}
        for p in parts:
            table.update(cache[(p, b)])
        load(vision + vlm, table)
        e = (finals() - ref).abs().mean().item()
        results[f"{name}_{b}bit"] = e
        print(f"{name:6s} {b}bit  action_err={e:.4f}", flush=True)
        load(vision + vlm, None)
        json.dump(results, open("eval_logs/quant13/backbone_quant.json", "w"), indent=1)
# full model: backbone 4/3 bit + expert r1.75 schedule 2222222224
with torch.no_grad():
    rec = [rbcq(m.weight.data.float(), 1.75, 0) for m in expert]
    expert_bank = {b: [r[b].to(m.weight.dtype) for r, m in zip(rec, expert)] for b in (2, 4)}
del rec
for b in (4, 3):
    table = {}
    table.update(cache[("vision", b)])
    table.update(cache[("vlm", b)])
    load(vision + vlm, table)
    e = (finals([2] * 9 + [4]) - ref).abs().mean().item()
    results[f"full_backbone{b}bit_expert2222222224"] = e
    print(f"full: backbone {b}bit + expert 2222222224  action_err={e:.4f}", flush=True)
    load(vision + vlm, None)
e = (finals([2] * 9 + [4]) - ref).abs().mean().item()
results["expert_only_2222222224"] = e
print(f"expert only 2222222224  action_err={e:.4f}", flush=True)
json.dump(results, open("eval_logs/quant13/backbone_quant.json", "w"), indent=1)
print("saved", flush=True)
