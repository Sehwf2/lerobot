"""Stage 2: does the ADP trajectory signal predict where low precision hurts?

For every recorded chunk (record_rollouts.py) computes the ADP windowed end-effector displacement of the executed
chunk, delta = sum_t ||p_{t+1} - p_t||; with body-frame composition each step moves the EEF by ||R_t v_t|| = ||v_t||,
so delta = sum ||(dx, dy, dz)|| over the 10 executed actions. The gate label follows ADP Eq. 16: coarse if delta
>= running mean of the episode so far, else fine. The signal that would gate chunk i is delta of chunk i-1.
Re-runs each chunk's input offline (2 noise seeds) with: backbone 3-bit, backbone 2-bit (vision+VLM, L6 BCQ),
action expert 2-bit (r1.75), all-bf16 reference, and reports per-chunk action error vs the gate / delta.
Usage: delta_corr.py <rollouts.pt>
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import bcq_objectives as bo  # noqa: E402
from rbcq import rbcq  # noqa: E402

ROLL = sys.argv[1]
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_object"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0]"))

data = torch.load(ROLL, weights_only=False)
S = data["samples"]
pg = model.paligemma_with_expert.paligemma
backbone = [m for m in pg.model.vision_tower.modules() if isinstance(m, torch.nn.Linear)] + \
           [m for m in pg.model.multi_modal_projector.modules() if isinstance(m, torch.nn.Linear)] + \
           [m for m in pg.model.language_model.modules() if isinstance(m, torch.nn.Linear)]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
expert = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
ORIG = {id(m): m.weight.data.detach().cpu().clone() for m in backbone + expert}


@torch.no_grad()
def q_backbone(width):
    out = {}
    for m in backbone:
        w = m.weight.data.float()
        out[id(m)] = torch.cat([bo.fit(w[i : i + 2048], "B_p6")[width] for i in range(0, w.shape[0], 2048)]).to(m.weight.dtype).cpu()
    return out


@torch.no_grad()
def q_expert(width):
    return {id(m): rbcq(m.weight.data.float(), 1.75, 0)[width].to(m.weight.dtype).cpu() for m in expert}


def load(table):
    with torch.no_grad():
        for m in backbone + expert:
            m.weight.data.copy_(table.get(id(m), ORIG[id(m)]).to(m.weight.device))


DT = -1.0 / STEPS
H, D = 10, 7
SEEDS = 2


def run_all():
    out = []
    with torch.inference_mode():
        for s in S:
            batch = {k: (v.float() if v.dtype == torch.float16 else v).to(dev) for k, v in s["batch"].items()}
            pad, pkv = prefix(batch)
            acts = []
            for sd in range(SEEDS):
                x = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(sd))
                for k in range(STEPS):
                    v, _ = expert_step(pad, pkv, x, 1.0 + k * DT, 0)
                    x = x + DT * v
                acts.append(x[0, :H, :D].float().cpu())
            out.append(torch.stack(acts))
    return torch.stack(out)  # [N, seeds, H, D]


configs = {"bf16": {}, "backbone3": q_backbone(3), "backbone2": q_backbone(2), "expert2": q_expert(2)}
A = {}
for name, table in configs.items():
    load(table)
    A[name] = run_all()
    print(f"ran {name}", flush=True)
load({})
ref = A["bf16"]
err = {k: (A[k] - ref).abs().mean((1, 2, 3)).numpy() for k in A if k != "bf16"}
seed_var = (ref[:, 0] - ref[:, 1]).abs().mean((1, 2)).numpy()

# ADP signal per chunk and gate (from the previous chunk of the same episode)
delta = np.array([np.linalg.norm(s["actions"][:, :3], axis=1).sum() for s in S])
grip_change = np.array([float(np.any(np.diff(np.sign(s["actions"][:, -1])) != 0)) for s in S])
prev_delta, gate = np.full(len(S), np.nan), np.full(len(S), -1)
for i, s in enumerate(S):
    if i > 0 and S[i - 1]["episode"] == s["episode"]:
        prev_delta[i] = delta[i - 1]
        hist = [delta[j] for j in range(i) if S[j]["episode"] == s["episode"]]
        gate[i] = int(delta[i - 1] >= np.mean(hist))  # 1 = coarse (prune / low precision), 0 = fine


def spearman(a, b):
    m = ~np.isnan(a) & ~np.isnan(b)
    ra, rb = np.argsort(np.argsort(a[m])), np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


res = {"n": len(S), "episodes": data["episodes"], "configs": {}}
print(f"chunks {len(S)} | coarse {np.sum(gate == 1)} fine {np.sum(gate == 0)} first-chunks {np.sum(gate == -1)}")
for k, e in err.items():
    row = {"mean": float(e.mean()),
           "fine_mean": float(e[gate == 0].mean()), "coarse_mean": float(e[gate == 1].mean()),
           "fine_over_coarse": float(e[gate == 0].mean() / e[gate == 1].mean()),
           "spearman_vs_prev_delta": spearman(e, prev_delta), "spearman_vs_own_delta": spearman(e, delta),
           "gripper_change_mean": float(e[grip_change == 1].mean()), "no_gripper_change_mean": float(e[grip_change == 0].mean()),
           "rel_to_seed_var_fine": float((e / seed_var)[gate == 0].mean()), "rel_to_seed_var_coarse": float((e / seed_var)[gate == 1].mean())}
    res["configs"][k] = row
    print(f"{k:10s} mean={row['mean']:.4f}  fine={row['fine_mean']:.4f} coarse={row['coarse_mean']:.4f} (fine/coarse={row['fine_over_coarse']:.2f})"
          f"  rho(err, prev delta)={row['spearman_vs_prev_delta']:+.2f} rho(err, own delta)={row['spearman_vs_own_delta']:+.2f}"
          f"  grip-change={row['gripper_change_mean']:.4f} vs {row['no_gripper_change_mean']:.4f}", flush=True)
res["per_chunk"] = {"delta": delta.tolist(), "gate": gate.tolist(), "seed_var": seed_var.tolist(), **{k: v.tolist() for k, v in err.items()}}
json.dump(res, open("eval_logs/quant13/delta_corr.json", "w"), indent=1)
print("saved", flush=True)
