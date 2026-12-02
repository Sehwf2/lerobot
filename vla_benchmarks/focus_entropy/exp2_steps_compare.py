"""Experiment 2: how do 2-step and 10-step denoised action chunks differ for the same observation and noise?

pi0.5 RoboCasa (state / action reorder as collect_robocasa.py --reorder). Frames: observations saved by
collect_robocasa.py (default: the seed-3000 run, not used for training the risk model), N per task.
For every frame and two noises A, B (seeded by frame index): chunks c2A, c10A, c2B, c10B (post-processed, env order:
base_motion 0:4, control_mode 4, ee_pos 5:8, ee_rot 8:11, gripper 11; first 50 actions = one executed chunk).
Metrics (per frame):
  d_steps     |c2A - c10A|   same noise, 2 vs 10 steps        (what the step count changes)
  d_noise10   |c10A - c10B|  same steps, different noise       (natural sampling variability)
  for ee_pos / ee_rot / gripper / base separately (mean abs over the chunk)
  grip_close_idx  first action index whose gripper command is > 0 (close), per chunk; difference 2 vs 10
  path ratio  ee_pos and ee_rot path length (sum |a_t|, these are per-step deltas) of c2A / c10A
Phase of the frame (from the saved states): grasp chunk = gripper open now and closed at the next inference.
Output <out>/exp2.npz + exp2_summary.json
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g or empty> vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/exp2_steps_compare.py [run_dir] [per_task] [cuda|cpu]
"""

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval_logs/focus_entropy/robocasa_confirm3000")
PER = int(sys.argv[2]) if len(sys.argv) > 2 else 40
dev = sys.argv[3] if len(sys.argv) > 3 else ("cuda" if torch.cuda.is_available() else "cpu")
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
H = 50
OUT = RUN / "exp2"
OUT.mkdir(exist_ok=True)

cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
cfg.compile_model = False
policy = PI05Policy.from_pretrained(MODEL, config=cfg).to(dev).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                     preprocessor_overrides={"device_processor": {"device": dev}})

# ---- frames: N per task, with phase from the next inference's gripper state
F, rows = {}, []
for pi, p in enumerate(sorted(glob.glob(str(RUN / "part*")))):
    f = dict(np.load(os.path.join(p, "frames.npz")))
    info = json.load(open(os.path.join(p, "eval_info.json")))
    tasks = [t["task_group"] for t in info["per_task"] for _ in t["metrics"]["successes"]]
    F[pi] = f
    for e, tn in zip(list(dict.fromkeys(f["episode"].tolist())), tasks):
        k = np.where(f["episode"] == e)[0]
        g = f["state"][k, 14]
        for j in range(len(k) - 1):
            rows.append({"part": pi, "i": int(k[j]), "task": tn, "grasp": bool(g[j] > 0.03 and g[j + 1] <= 0.03)})
rng = np.random.default_rng(0)
sel = []
for tn in sorted({r["task"] for r in rows}):
    rs = [r for r in rows if r["task"] == tn]
    g = [r for r in rs if r["grasp"]]
    o = [r for r in rs if not r["grasp"]]
    ng = min(len(g), PER // 2)                                       # oversample grasp chunks (half if available)
    pick = list(rng.choice(len(g), ng, replace=False)) if ng else []
    sel += [g[i] for i in pick] + [o[i] for i in rng.choice(len(o), min(len(o), PER - ng), replace=False)]
print(f"{len(sel)} frames ({sum(r['grasp'] for r in sel)} grasp chunks) on {dev}", flush=True)


@torch.no_grad()
def chunk(r, noise, steps):
    f = F[r["part"]]
    i = r["i"]
    obs = {}
    for k in f:
        if k.startswith("img_"):
            obs["observation.images." + k[4:]] = torch.from_numpy(f[k][i]).float().permute(2, 0, 1)[None] / 255.0
    obs["observation.state"] = torch.from_numpy(f["state"][i]).float()[None][..., S_E2M]
    obs["task"] = [str(f["task"][i])]
    b = pre(obs)
    policy.model.sample_noise = lambda shape, device: noise.to(device)
    c = policy.predict_action_chunk(b, num_steps=steps)[:, :H]
    return post(c)[..., A_M2E][0].float().cpu().numpy()          # (H, 12) env order


def close_idx(c):
    j = np.where(c[:, 11] > 0)[0]
    return int(j[0]) if len(j) else -1


G = {"pos": slice(5, 8), "rot": slice(8, 11), "grip": slice(11, 12), "base": slice(0, 4)}
res = []
t0 = time.time()
for n, r in enumerate(sel):
    shape = (1, cfg.chunk_size, cfg.max_action_dim)
    nA = torch.randn(shape, generator=torch.Generator().manual_seed(2 * r["i"] + 10 ** 6 * r["part"]))
    nB = torch.randn(shape, generator=torch.Generator().manual_seed(2 * r["i"] + 1 + 10 ** 6 * r["part"]))
    c2A, c10A, c10B, c2B = chunk(r, nA, 2), chunk(r, nA, 10), chunk(r, nB, 10), chunk(r, nB, 2)
    m = {"task": r["task"], "grasp": r["grasp"]}
    for gname, sl in G.items():
        m[f"d_steps_{gname}"] = float(np.abs(c2A[:, sl] - c10A[:, sl]).mean())
        m[f"d_noise10_{gname}"] = float(np.abs(c10A[:, sl] - c10B[:, sl]).mean())
        m[f"d_noise2_{gname}"] = float(np.abs(c2A[:, sl] - c2B[:, sl]).mean())
    for nm, a, bb in (("pos", c2A[:, 5:8], c10A[:, 5:8]), ("rot", c2A[:, 8:11], c10A[:, 8:11])):
        pa, pb = np.linalg.norm(a, axis=1).sum(), np.linalg.norm(bb, axis=1).sum()
        m[f"path_ratio_{nm}"] = float(pa / max(pb, 1e-9))
        # jitter: action-to-action change (smoothness), 2 vs 10
        m[f"jerk_ratio_{nm}"] = float(np.abs(np.diff(a, axis=0)).sum() / max(np.abs(np.diff(bb, axis=0)).sum(), 1e-9))
    m["close2"], m["close10"], m["close10B"] = close_idx(c2A), close_idx(c10A), close_idx(c10B)
    m["grip_sign_flip_2v10"] = float(np.mean((c2A[:, 11] > 0) != (c10A[:, 11] > 0)))
    m["grip_sign_flip_noise10"] = float(np.mean((c10A[:, 11] > 0) != (c10B[:, 11] > 0)))
    res.append(m)
    if n % 20 == 0:
        print(f"[{n + 1}/{len(sel)}] {time.time() - t0:.0f}s", flush=True)
json.dump(res, open(OUT / "exp2_rows.json", "w"))

# ---- summary
def agg(rs, key):
    v = np.array([x[key] for x in rs])
    return round(float(np.median(v)), 4)


summary = {}
for name, rs in (("all", res), ("grasp", [x for x in res if x["grasp"]]), ("non-grasp", [x for x in res if not x["grasp"]]),
                 *[(t, [x for x in res if x["task"] == t]) for t in sorted({x["task"] for x in res})]):
    if not rs:
        continue
    s = {"n": len(rs)}
    for gname in G:
        s[f"{gname}: steps / noise10 / noise2"] = [agg(rs, f"d_steps_{gname}"), agg(rs, f"d_noise10_{gname}"), agg(rs, f"d_noise2_{gname}")]
    for k in ("path_ratio_pos", "path_ratio_rot", "jerk_ratio_pos", "jerk_ratio_rot"):
        s[k] = agg(rs, k)
    s["grip_flip 2v10 / noise10"] = [round(float(np.mean([x["grip_sign_flip_2v10"] for x in rs])), 4),
                                     round(float(np.mean([x["grip_sign_flip_noise10"] for x in rs])), 4)]
    both = [x for x in rs if x["close2"] >= 0 and x["close10"] >= 0]
    s["close in chunk: 2 / 10 / 10B"] = [float(np.mean([x["close2"] >= 0 for x in rs])), float(np.mean([x["close10"] >= 0 for x in rs])),
                                         float(np.mean([x["close10B"] >= 0 for x in rs]))]
    s["close idx (2 - 10) median, n"] = [float(np.median([x["close2"] - x["close10"] for x in both])) if both else None, len(both)]
    summary[name] = s
json.dump(summary, open(OUT / "exp2_summary.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps(summary, indent=1, ensure_ascii=False))
