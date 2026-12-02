"""Per-camera instruction -> image attention entropy for the attention viewer (adds to its data.json).

Same prefix run as attn_overlay.py (state reordered as in the closed loops). For every LLM layer, head and instruction
query, the attention over the image keys of ONE camera (256 patches) is renormalized and its entropy taken (normalized
by log 256), then averaged over queries and heads -> per frame (layers, cams); 'all layers' = mean over layers.
Also the share of the image attention that goes to each camera (mass, before renormalizing).
Adds frames[j]['ent_cam'] (layers + 1, cams; last row = layer mean) and frames[j]['mass_cam'] (cams) to data.json.
usage (RoboCasa venv): [CUDA_VISIBLE_DEVICES=<g>] vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/attn_cam_entropy.py [run_dir] [cuda|cpu] [max_episodes]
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
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval_logs/focus_entropy/robocasa_confirm3000")
dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
MAXE = int(sys.argv[3]) if len(sys.argv) > 3 else 10 ** 9
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
VIEW = Path("eval_logs/focus_entropy/viewer_adaptive_steps/attn")
if dev == "cpu":
    torch.set_num_threads(int(os.environ.get("NTHREADS", "32")))

cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
cfg.compile_model = False
policy = PI05Policy.from_pretrained(MODEL, config=cfg).to(dev).eval()
pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                  preprocessor_overrides={"device_processor": {"device": dev}})
tok = next(s.input_tokenizer for s in pre.steps if getattr(s, "input_tokenizer", None) is not None)
model = policy.model
lm = model.paligemma_with_expert.paligemma.model.language_model
LAYER = {id(l.self_attn): i for i, l in enumerate(lm.layers)}
L, NH = len(lm.layers), lm.config.num_attention_heads
CAMS = [k.split("observation.images.")[1] for k in cfg.image_features]
NC = len(CAMS)
CUR = {}
_orig = mg.eager_attention_forward


def capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = LAYER.get(id(module))
    if li is not None and "img" in CUR:
        a = w[0].float()[:, CUR["ins"]][:, :, CUR["img"]]                     # (heads, queries, 768)
        a = a.reshape(a.shape[0], a.shape[1], NC, 256)
        m = a.sum(-1)                                                         # (heads, queries, cams)
        p = a / m[..., None].clamp_min(1e-30)
        h = -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(256)
        CUR["ent"][li] = h.mean((0, 1)).cpu().numpy()
        CUR["mass"][li] = (m / m.sum(-1, keepdim=True)).mean((0, 1)).cpu().numpy()
    return out, w


mg.eager_attention_forward = capture
D = json.load(open(VIEW / "data.json"))
byk = {e["key"]: e for e in D["episodes"]}
t0, done = time.time(), 0
with torch.no_grad():
    for p in sorted(glob.glob(str(RUN / "part*"))):
        f = dict(np.load(os.path.join(p, "frames.npz")))
        info = json.load(open(os.path.join(p, "eval_info.json")))
        order = [(t["task_group"], i) for t in info["per_task"] for i in range(len(t["metrics"]["successes"]))]
        for e, (task, i) in zip(list(dict.fromkeys(f["episode"].tolist())), order):
            key = f"{task}_{i}"
            if key not in byk or done >= MAXE:
                continue
            for j, k in enumerate(np.where(f["episode"] == e)[0]):
                obs = {"observation.images." + c: torch.from_numpy(f["img_" + c][k]).float().permute(2, 0, 1)[None] / 255.0
                       for c in CAMS}
                obs["observation.state"] = torch.from_numpy(f["state"][k]).float()[None][..., S_E2M]
                t = str(f["task"][k])
                obs["task"] = [t]
                b = pre(obs)
                images, img_masks = policy._preprocess_images(b)
                states, state_masks = policy._prepare_memory_states(b)
                embs, pad, att = model.embed_prefix(images, img_masks, b[OBS_LANGUAGE_TOKENS],
                                                    b[OBS_LANGUAGE_ATTENTION_MASK], states, state_masks)
                n_img_tok = pad.shape[1] - b[OBS_LANGUAGE_TOKENS].shape[1]
                cleaned = t.strip().replace("_", " ").replace("\n", " ")
                n_ins = len(tok(f"Task: {cleaned},", add_special_tokens=True)["input_ids"])
                n_head = len(tok("Task:", add_special_tokens=True)["input_ids"])
                CUR.update(img=torch.arange(n_img_tok).to(dev), ins=torch.arange(n_img_tok + n_head, n_img_tok + n_ins - 1).to(dev),
                           ent=np.zeros((L, NC), np.float32), mass=np.zeros((L, NC), np.float32))
                lm.config._attn_implementation = "eager"
                lm.forward(inputs_embeds=embs, attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                           position_ids=torch.cumsum(pad, dim=1) - 1, use_cache=False)
                ent = np.concatenate([CUR["ent"], CUR["ent"].mean(0, keepdims=True)], 0)
                byk[key]["frames"][j]["ent_cam"] = np.round(ent, 4).tolist()
                byk[key]["frames"][j]["mass_cam"] = np.round(CUR["mass"].mean(0), 4).tolist()
            done += 1
            print(f"[{done}] {key} {time.time() - t0:.0f}s", flush=True)
json.dump(D, open(VIEW / "data.json", "w"), ensure_ascii=False)
print(f"done {done} episodes {time.time() - t0:.0f}s", flush=True)
