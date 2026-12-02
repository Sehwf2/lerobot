"""Offline comparison of denoising time schedules (where the Euler steps are placed between t = 1 noise and t = 0 actions).

Idea: the model was trained with t ~ Beta(1.5, 1) (mostly the noisy end), so take steps only where it was trained
well and then jump straight to t = 0 (the jump returns the model's estimate of the mean clean action at that point).
Schedules (lists of times, Euler x <- x + (t_next - t) * v(x, t)):
  1step   [1, 0]                  2step   [1, .5, 0] (closed-loop baseline)
  j09     [1, .9, 0]              j08     [1, .8, 0]
  fine3   [1, .9, .8, .7, 0]      uni4    [1, .75, .5, .25, 0]       uni10  10 uniform steps (checkpoint default)
pi0.5 RoboCasa (state / action reorder), the frames of experiment 2 (exp2_steps_compare.py selection), 4 noises per
frame (shared by all schedules). Per schedule and frame (post-processed env-order chunks, first 50 actions):
  jerk_pos / jerk_rot   mean |a_{t+1} - a_t| of ee_pos / ee_rot deltas (mean over noises)
  path_pos              sum_t |ee_pos delta_t| (how far the chunk moves)
  spread_pos/rot/grip   std over the 4 noises, mean over positions (sampling variability)
  close_std             std over noises of the first close index (frames where >= 2 noises close)
  d10_pos / d2_pos      mean |chunk - uni10 chunk| and |chunk - 2step chunk|, same noise (ee_pos)
Output <run>/exp_schedule/rows.json + summary.json (medians, all / grasp chunks, and ratios to 2step).
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g> vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/exp_schedule_compare.py [run_dir] [per_task]
"""

import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval_logs/focus_entropy/robocasa_confirm3000")
PER = int(sys.argv[2]) if len(sys.argv) > 2 else 40
dev = "cuda"
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
H, NOISES = 50, 4
SCHED = {"1step": [1, 0], "2step": [1, .5, 0], "j09": [1, .9, 0], "j08": [1, .8, 0], "fine3": [1, .9, .8, .7, 0],
         "uni4": [1, .75, .5, .25, 0], "uni10": list(np.linspace(1, 0, 11))}
OUT = RUN / "exp_schedule"
OUT.mkdir(exist_ok=True)
CUR = {"times": None}


def euler_schedule(denoise_fn, noise, num_steps, **kw):   # replaces the uniform openpi loop (no RTC here)
    x = noise
    ts = CUR["times"]
    for t, tn in zip(ts[:-1], ts[1:]):
        tt = torch.tensor(float(t), dtype=torch.float32, device=noise.device).expand(noise.shape[0])
        x = x + (float(tn) - float(t)) * denoise_fn(x, tt)
    return x


mp.euler_integrate = euler_schedule

cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
cfg.compile_model = False
policy = PI05Policy.from_pretrained(MODEL, config=cfg).to(dev).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                     preprocessor_overrides={"device_processor": {"device": dev}})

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
    ng = min(len(g), PER // 2)
    pick = list(rng.choice(len(g), ng, replace=False)) if ng else []
    sel += [g[i] for i in pick] + [o[i] for i in rng.choice(len(o), min(len(o), PER - ng), replace=False)]
print(f"{len(sel)} frames ({sum(r['grasp'] for r in sel)} grasp chunks), schedules {list(SCHED)}", flush=True)


@torch.no_grad()
def chunk(b, noise, times):
    CUR["times"] = times
    policy.model.sample_noise = lambda shape, device: noise.to(device)
    c = policy.predict_action_chunk(b, num_steps=len(times) - 1)[:, :H]
    return post(c)[..., A_M2E][0].float().cpu().numpy()


def close_idx(c):
    j = np.where(c[:, 11] > 0)[0]
    return int(j[0]) if len(j) else -1


res = []
t0 = time.time()
for n, r in enumerate(sel):
    f = F[r["part"]]
    i = r["i"]
    obs = {"observation.images." + k[4:]: torch.from_numpy(f[k][i]).float().permute(2, 0, 1)[None] / 255.0
           for k in f if k.startswith("img_")}
    obs["observation.state"] = torch.from_numpy(f["state"][i]).float()[None][..., S_E2M]
    obs["task"] = [str(f["task"][i])]
    b = pre(obs)
    shape = (1, cfg.chunk_size, cfg.max_action_dim)
    nz = [torch.randn(shape, generator=torch.Generator().manual_seed(NOISES * i + s + 10 ** 6 * r["part"])) for s in range(NOISES)]
    C = {name: np.array([chunk(b, z, ts) for z in nz]) for name, ts in SCHED.items()}   # (4, 50, 12)
    m = {"task": r["task"], "grasp": r["grasp"]}
    for name, c in C.items():
        pos, rot = c[..., 5:8], c[..., 8:11]
        m[f"{name}/jerk_pos"] = float(np.abs(np.diff(pos, axis=1)).mean())
        m[f"{name}/jerk_rot"] = float(np.abs(np.diff(rot, axis=1)).mean())
        m[f"{name}/path_pos"] = float(np.linalg.norm(pos, axis=-1).sum(-1).mean())
        m[f"{name}/spread_pos"] = float(pos.std(0).mean())
        m[f"{name}/spread_rot"] = float(rot.std(0).mean())
        m[f"{name}/spread_grip"] = float(c[..., 11].std(0).mean())
        ci = [close_idx(x) for x in c]
        ci = [x for x in ci if x >= 0]
        m[f"{name}/close_std"] = float(np.std(ci)) if len(ci) >= 2 else None
        m[f"{name}/close_frac"] = len(ci) / NOISES
        m[f"{name}/d10_pos"] = float(np.abs(pos - C["uni10"][..., 5:8]).mean())
        m[f"{name}/d2_pos"] = float(np.abs(pos - C["2step"][..., 5:8]).mean())
    res.append(m)
    if n % 20 == 0:
        print(f"[{n + 1}/{len(sel)}] {time.time() - t0:.0f}s", flush=True)
json.dump(res, open(OUT / "rows.json", "w"))

METRICS = ["jerk_pos", "jerk_rot", "path_pos", "spread_pos", "spread_rot", "spread_grip", "close_std", "close_frac",
           "d10_pos", "d2_pos"]
summary = {}
for sub, rs in (("all", res), ("grasp", [x for x in res if x["grasp"]])):
    s = {}
    for name in SCHED:
        s[name] = {}
        for k in METRICS:
            v = np.array([x[f"{name}/{k}"] for x in rs if x[f"{name}/{k}"] is not None], float)
            s[name][k] = round(float(np.median(v)), 5)
            if k not in ("d2_pos", "close_frac"):                         # per-frame ratio to 2step, median
                b2 = np.array([x[f"2step/{k}"] for x in rs if x[f"{name}/{k}"] is not None and x[f"2step/{k}"]], float)
                vv = np.array([x[f"{name}/{k}"] for x in rs if x[f"{name}/{k}"] is not None and x[f"2step/{k}"]], float)
                s[name][k + "_vs2"] = round(float(np.median(vv / b2)), 3) if len(b2) and k != "d10_pos" else None
    summary[sub] = s
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
for sub in summary:
    print(f"\n== {sub} (median; ratio to 2step in brackets)")
    print(f"{'sched':6s} " + " ".join(f"{k:>16s}" for k in METRICS))
    for name, s in summary[sub].items():
        cells = []
        for k in METRICS:
            r_ = s.get(k + "_vs2")
            cells.append(f"{s[k]:.4f}" + (f" ({r_:.2f})" if r_ is not None else "       "))
        print(f"{name:6s} " + " ".join(f"{c:>16s}" for c in cells))
