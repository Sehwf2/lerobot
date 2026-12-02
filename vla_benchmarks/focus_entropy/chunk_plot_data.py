"""Data for a local viewer that plots 2-step vs 10-step action chunks dimension by dimension (x, y, z, rotation, gripper).

pi0.5 RoboCasa (state / action reorder), saved observations of the seed-3000 run (episodes with broken renders skipped).
Per task PER frames (half grasp chunks: gripper open now, closed at the next inference), and for each frame two noises
A and B (seeded by frame); for every (noise, step count in STEPS) the post-processed env-order chunk (first 50 actions =
the actions one closed-loop inference executes). The same noise is used for every step count, so differences between
2 and 10 steps on one noise are due to the step count alone; A vs B shows the sampling variability.
Writes eval_logs/focus_entropy/viewer_adaptive_steps/chunks/data.json and one jpg (3 cameras) per frame.
usage (RoboCasa venv): [CUDA_VISIBLE_DEVICES=<g>] vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/chunk_plot_data.py [cuda|cpu] [per_task]
"""

import glob
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
PER = int(sys.argv[2]) if len(sys.argv) > 2 else 6
if dev == "cpu":
    torch.set_num_threads(int(os.environ.get("NTHREADS", "32")))
RUN = Path("eval_logs/focus_entropy/robocasa_confirm3000")
VIEW = Path("eval_logs/focus_entropy/viewer_adaptive_steps/chunks")
(VIEW / "f").mkdir(parents=True, exist_ok=True)
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
STEPS = [2, 10]
H = 50

cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
cfg.compile_model = False
policy = PI05Policy.from_pretrained(MODEL, config=cfg).to(dev).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                     preprocessor_overrides={"device_processor": {"device": dev}})
CAMS = [k.split("observation.images.")[1] for k in cfg.image_features]

rows = []
F = {}
for pi, p in enumerate(sorted(glob.glob(str(RUN / "part*")))):
    f = dict(np.load(os.path.join(p, "frames.npz")))
    F[pi] = f
    info = json.load(open(os.path.join(p, "eval_info.json")))
    order = [(t["task_group"], i, bool(x)) for t in info["per_task"] for i, x in enumerate(t["metrics"]["successes"])]
    for e, (task, i, ok) in zip(list(dict.fromkeys(f["episode"].tolist())), order):
        k = np.where(f["episode"] == e)[0]
        broken = any((f["img_" + c][kk].max(-1) < 12).mean() > 0.3 for kk in k for c in CAMS)
        if broken:
            continue
        g = f["state"][k, 14]
        for j in range(len(k) - 1):
            rows.append({"pi": pi, "k": int(k[j]), "task": task, "ep": i, "ok": ok, "inf": j,
                         "grasp": bool(g[j] > 0.03 and g[j + 1] <= 0.03)})
rng = np.random.default_rng(0)
sel = []
for t in sorted({r["task"] for r in rows}):
    rs = [r for r in rows if r["task"] == t]
    g = [r for r in rs if r["grasp"]]
    o = [r for r in rs if not r["grasp"]]
    ng = min(len(g), PER // 2)
    sel += [g[i] for i in rng.choice(len(g), ng, replace=False)] + [o[i] for i in rng.choice(len(o), PER - ng, replace=False)]
print(f"{len(sel)} frames on {dev}", flush=True)

out = []
t0 = time.time()
with torch.no_grad():
    for n, r in enumerate(sel):
        f = F[r["pi"]]
        k = r["k"]
        obs = {"observation.images." + c: torch.from_numpy(f["img_" + c][k]).float().permute(2, 0, 1)[None] / 255.0 for c in CAMS}
        obs["observation.state"] = torch.from_numpy(f["state"][k]).float()[None][..., S_E2M]
        obs["task"] = [str(f["task"][k])]
        b = pre(obs)
        shape = (1, cfg.chunk_size, cfg.max_action_dim)
        ch = {}
        for nz in ("A", "B"):
            noise = torch.randn(shape, generator=torch.Generator().manual_seed(2 * k + (nz == "B") + 10 ** 6 * r["pi"]))
            for s in STEPS:
                policy.model.sample_noise = lambda shape, device: noise.to(device)
                c = policy.predict_action_chunk(b, num_steps=s)[:, :H]
                ch[f"{s}{nz}"] = np.round(post(c)[..., A_M2E][0].float().cpu().numpy(), 5).tolist()
        jpg = f"f/{n}.jpg"
        cv2.imwrite(str(VIEW / jpg), np.concatenate([f["img_" + c][k] for c in CAMS], 1)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 85])
        out.append({"task": r["task"], "ep": r["ep"], "ok": r["ok"], "inf": r["inf"], "grasp": r["grasp"],
                    "instr": str(f["task"][k]), "jpg": jpg, "chunks": ch})
        print(f"[{n + 1}/{len(sel)}] {time.time() - t0:.0f}s", flush=True)
json.dump({"cams": CAMS, "steps": STEPS, "frames": out}, open(VIEW / "data.json", "w"))
print("done", flush=True)
