"""Offline check of attention-guided camera masking (cam_mask.py) before a closed loop.

Frames of experiment 2 (exp2_steps_compare.py selection on the seed-3000 run, frames with broken renders skipped),
2 denoising steps [1, .5, 0] (the closed-loop baseline). For every frame, with the SAME noise A: the full chunk and
the chunk with one camera dropped from layer 5 on, for every mode (share / entropy / left / random), plus the full
chunk with a second noise B (natural sampling variability, the yardstick). Post-processed env-order chunks, 50 actions.
  d_pos     mean |chunk - full chunk| of ee_pos (same noise)       vs  noise   mean |full B - full A|
  d_rot, d_grip, grip_flip (share of actions whose gripper sign differs from the full chunk)
  dropped   which camera each mode dropped (share of frames)
Output <run>/exp_cammask/summary.json
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g> vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/exp_cammask_offline.py [per_task]
"""

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cam_mask as cm  # noqa: E402
from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.policies import make_pre_post_processors  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import PI05Policy  # noqa: E402

PER = int(sys.argv[1]) if len(sys.argv) > 1 else 40
RUN = Path("eval_logs/focus_entropy/robocasa_confirm3000")
OUT = RUN / "exp_cammask"
OUT.mkdir(exist_ok=True)
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
MODES = ["share", "entropy", "left", "random"]
dev = "cuda"

cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
cfg.compile_model = False
policy = PI05Policy.from_pretrained(MODEL, config=cfg).to(dev).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                     preprocessor_overrides={"device_processor": {"device": dev}})
tok = next(s.input_tokenizer for s in pre.steps if getattr(s, "input_tokenizer", None) is not None)
CAMS = [k.split("observation.images.")[1] for k in cfg.image_features]
cm.install(policy, "none")

F, rows = {}, []
for pi, p in enumerate(sorted(glob.glob(str(RUN / "part*")))):
    f = dict(np.load(os.path.join(p, "frames.npz")))
    F[pi] = f
    info = json.load(open(os.path.join(p, "eval_info.json")))
    tasks = [t["task_group"] for t in info["per_task"] for _ in t["metrics"]["successes"]]
    for e, tn in zip(list(dict.fromkeys(f["episode"].tolist())), tasks):
        k = np.where(f["episode"] == e)[0]
        if any((f["img_" + c][kk].max(-1) < 12).mean() > 0.3 for kk in k for c in CAMS):
            continue                                                         # broken render episode
        g = f["state"][k, 14]
        for j in range(len(k) - 1):
            rows.append({"part": pi, "i": int(k[j]), "task": tn, "grasp": bool(g[j] > 0.03 and g[j + 1] <= 0.03)})
rng = np.random.default_rng(0)
sel = []
for tn in sorted({r["task"] for r in rows}):
    rs = [r for r in rows if r["task"] == tn]
    g = [r for r in rs if r["grasp"]]
    o = [r for r in rs if not r["grasp"]]
    ng = min(len(g), PER // 2)
    sel += [g[i] for i in rng.choice(len(g), ng, replace=False)] + [o[i] for i in rng.choice(len(o), min(len(o), PER - ng), replace=False)]
print(f"{len(sel)} frames", flush=True)


@torch.no_grad()
def chunk(b, task, noise, mode):
    cm.S["mode"] = mode
    cm.begin(tok, task, len(CAMS) * 256)
    policy.model.sample_noise = lambda shape, device: noise.to(device)
    c = policy.predict_action_chunk(b, num_steps=2)[:, :50]
    return post(c)[..., A_M2E][0].float().cpu().numpy(), cm.S["drop"]


res = {m: {"d_pos": [], "d_rot": [], "d_grip": [], "grip_flip": [], "drop": []} for m in MODES}
noise_ref = {"d_pos": [], "d_rot": [], "d_grip": [], "grip_flip": []}
t0 = time.time()
for n, r in enumerate(sel):
    f = F[r["part"]]
    i = r["i"]
    obs = {"observation.images." + c: torch.from_numpy(f["img_" + c][i]).float().permute(2, 0, 1)[None] / 255.0 for c in CAMS}
    obs["observation.state"] = torch.from_numpy(f["state"][i]).float()[None][..., S_E2M]
    task = str(f["task"][i])
    obs["task"] = [task]
    b = pre(obs)
    shape = (1, cfg.chunk_size, cfg.max_action_dim)
    nA = torch.randn(shape, generator=torch.Generator().manual_seed(2 * i + 10 ** 6 * r["part"]))
    nB = torch.randn(shape, generator=torch.Generator().manual_seed(2 * i + 1 + 10 ** 6 * r["part"]))
    full, _ = chunk(b, task, nA, "none")
    fullB, _ = chunk(b, task, nB, "none")

    def diff(x, y, into):
        into["d_pos"].append(float(np.abs(x[:, 5:8] - y[:, 5:8]).mean()))
        into["d_rot"].append(float(np.abs(x[:, 8:11] - y[:, 8:11]).mean()))
        into["d_grip"].append(float(np.abs(x[:, 11] - y[:, 11]).mean()))
        into["grip_flip"].append(float(np.mean((x[:, 11] > 0) != (y[:, 11] > 0))))
    diff(fullB, full, noise_ref)
    for m in MODES:
        c, d = chunk(b, task, nA, m)
        diff(c, full, res[m])
        res[m]["drop"].append(d)
    if n % 50 == 0:
        print(f"[{n + 1}/{len(sel)}] {time.time() - t0:.0f}s", flush=True)

summary = {"frames": len(sel), "noise_A_vs_B": {k: round(float(np.median(v)), 4) for k, v in noise_ref.items()}}
for m in MODES:
    s = {k: round(float(np.median(v)), 4) for k, v in res[m].items() if k != "drop"}
    s["d_pos / noise"] = round(float(np.median(np.array(res[m]["d_pos"]) / np.maximum(np.array(noise_ref["d_pos"]), 1e-9))), 3)
    dr = np.array(res[m]["drop"])
    s["dropped"] = {c: round(float(np.mean(dr == j)), 3) for j, c in enumerate(CAMS)}
    summary[m] = s
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
