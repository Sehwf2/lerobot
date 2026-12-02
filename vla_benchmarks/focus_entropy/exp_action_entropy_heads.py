"""Per-head version of exp_action_entropy.py: action->action attention entropy of every expert (layer, head).

Offline check before a closed loop with an adaptive execution length. pi0.5 RoboCasa (state / action reorder), the
frames of experiment 2 (exp2_steps_compare.py selection: seed-3000 run, per_task frames per task, grasp chunks
oversampled). For every frame, 4 noises (seeded by frame), 2 denoising steps each (the closed-loop default):
  per action position t (0..49), per expert layer, PER HEAD (no head mean), last denoising step, mean over the 4 noises:
    ent_a2a   entropy of the attention of action query t over the 50 action keys (renormalized), / log 50
    mass_a2a  share of the attention of action query t that goes to action keys (rest: image / text / state prefix)
  spread      per position, std over the 4 noises of the post-processed actions (env order), for ee_pos, ee_rot,
              gripper; the direct measure of 'the model is unsure about action t'
  toggle      position of the first gripper sign change in noise A's chunk (-1 if none)
  label       for grasp chunks (gripper open now, closed at the next inference): held (0) / failed (1) as
              lead_time_risk.py (-1 for other frames)
Output <run>/exp_action_entropy/rows_heads.npz (ent / mass: (frames, layers, heads, 50)); analysis in exp_action_heads_analyze.py.
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g> vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/exp_action_entropy_heads.py [run_dir] [per_task]
"""

import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.pi05.modeling_pi05 import PI05Policy

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval_logs/focus_entropy/robocasa_confirm3000")
PER = int(sys.argv[2]) if len(sys.argv) > 2 else 40
dev = "cuda"
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
H, NOISES, STEPS = 50, 4, 2
OUT = RUN / "exp_action_entropy"
OUT.mkdir(exist_ok=True)

cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
cfg.compile_model = False
policy = PI05Policy.from_pretrained(MODEL, config=cfg).to(dev).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                     preprocessor_overrides={"device_processor": {"device": dev}})
EXPERT = {id(l.self_attn): i for i, l in enumerate(policy.model.paligemma_with_expert.gemma_expert.model.layers)}
NL = len(EXPERT)
NHEAD = policy.model.paligemma_with_expert.gemma_expert.config.num_attention_heads
CAP = {"on": False, "step": 0, "ent": None, "mass": None, "n": 0}

_orig_eager = mg.eager_attention_forward


def _capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = EXPERT.get(id(module))
    if CAP["on"] and li is not None:
        p = w[0].float()                                   # (heads, 50 action queries, prefix + 50 keys)
        a = p[:, :, -H:]
        mass = a.sum(-1)                                   # (heads, 50)
        q = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
        ent = -(q * torch.log(q.clamp_min(1e-30))).sum(-1) / math.log(H)
        CAP["ent"][CAP["step"], li] = ent.cpu().numpy()
        CAP["mass"][CAP["step"], li] = mass.cpu().numpy()
        CAP["n"] += 1
        if li == NL - 1:
            CAP["step"] += 1
    return out, w


mg.eager_attention_forward = _capture

# ---- frames (same selection as exp2_steps_compare.py) + grasp labels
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
            grasp = bool(g[j] > 0.03 and g[j + 1] <= 0.03)
            lab = -1
            if grasp and j + 2 < len(k):
                if 0.005 < g[j + 1] < 0.035 and 0.005 < g[j + 2] < 0.035:
                    lab = 0
                elif g[j + 1] < 0.005 or g[j + 2] < 0.005 or g[j + 2] > 0.03:
                    lab = 1
            rows.append({"part": pi, "i": int(k[j]), "task": tn, "grasp": grasp, "label": lab})
rng = np.random.default_rng(0)
sel = []
for tn in sorted({r["task"] for r in rows}):
    rs = [r for r in rows if r["task"] == tn]
    g = [r for r in rs if r["grasp"]]
    o = [r for r in rs if not r["grasp"]]
    ng = min(len(g), PER // 2)
    pick = list(rng.choice(len(g), ng, replace=False)) if ng else []
    sel += [g[i] for i in pick] + [o[i] for i in rng.choice(len(o), min(len(o), PER - ng), replace=False)]
print(f"{len(sel)} frames ({sum(r['grasp'] for r in sel)} grasp chunks, {NL} expert layers) on {dev}", flush=True)


@torch.no_grad()
def run(r, noise):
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
    CAP.update(on=True, step=0, ent=np.zeros((STEPS, NL, NHEAD, H), np.float32), mass=np.zeros((STEPS, NL, NHEAD, H), np.float32))
    c = policy.predict_action_chunk(b, num_steps=STEPS)[:, :H]
    CAP["on"] = False
    assert CAP["step"] == STEPS, f"captured {CAP['step']} denoising steps"
    return post(c)[..., A_M2E][0].float().cpu().numpy(), CAP["ent"].copy(), CAP["mass"].copy()


out = {k: [] for k in ("ent", "mass", "chunks", "toggle", "label", "grasp", "task", "part", "i")}
t0 = time.time()
for n, r in enumerate(sel):
    shape = (1, cfg.chunk_size, cfg.max_action_dim)
    E, M, C = [], [], []
    for s in range(NOISES):
        nz = torch.randn(shape, generator=torch.Generator().manual_seed(NOISES * r["i"] + s + 10 ** 6 * r["part"]))
        c, e, m = run(r, nz)
        C.append(c); E.append(e[-1]); M.append(m[-1])
    C = np.array(C)
    sg = np.sign(C[0, :, 11])
    ch = np.where(sg[1:] != sg[:-1])[0]
    out["ent"].append(np.mean(E, 0)); out["mass"].append(np.mean(M, 0)); out["chunks"].append(C)
    out["toggle"].append(int(ch[0] + 1) if len(ch) else -1)
    for k in ("label", "grasp", "task", "part", "i"):
        out[k].append(r[k])
    if n % 20 == 0:
        print(f"[{n + 1}/{len(sel)}] {time.time() - t0:.0f}s", flush=True)
np.savez(OUT / "rows_heads.npz", **{k: np.array(v) for k, v in out.items()})
print(f"saved {OUT / 'rows.npz'} ({time.time() - t0:.0f}s)", flush=True)
