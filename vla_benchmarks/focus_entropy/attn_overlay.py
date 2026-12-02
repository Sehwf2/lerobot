"""Where does pi0.5's VLM look? Raw instruction -> image attention maps (no learned weights) for a local video viewer.

Frames: the observations saved at every inference by collect_robocasa.py (default: the seed-3000 run, episodes that
also have an eval video, i.e. the first 10 of every task). For every frame the VLM prefix is re-run (as
focus_stage1.py, condition orig, with the state reorder of the closed loops) and, for every LLM layer, the attention of
the instruction-word queries to the image tokens is taken (renormalized over image keys, mean over instruction queries
and over the 8 heads) -> a distribution over the 3 cameras x 16 x 16 patches (224 px / 14 px). Also the raw normalized
entropy of that distribution per layer and head (t2i_H, the quantity the risk score was built from, here unweighted).
Output <run>/attn_overlay/: maps.npz (maps (frames, layers, cams, 16, 16) float16, ent (frames, layers, heads), meta)
and per-episode viewer assets in eval_logs/focus_entropy/viewer_adaptive_steps/attn/ (jpg frames, uint8 map files,
data.json); the page is built by build_attn_viewer.py.
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g> vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/attn_overlay.py [run_dir]
"""

import glob
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

RUN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("eval_logs/focus_entropy/robocasa_confirm3000")
dev = "cuda"
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
VIEW = Path("eval_logs/focus_entropy/viewer_adaptive_steps/attn")
OUT = RUN / "attn_overlay"
OUT.mkdir(exist_ok=True)
(VIEW / "f").mkdir(parents=True, exist_ok=True)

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
CAMS = [k.split("observation.images.")[1] for k in cfg.image_features]   # model camera order
CUR = {}
_orig = mg.eager_attention_forward


def capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = LAYER.get(id(module))
    if li is not None and "img" in CUR:
        a = w[0].float()[:, CUR["ins"]][:, :, CUR["img"]]                 # (heads, instr queries, image keys)
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
        h = -(a * torch.log(a.clamp_min(1e-30))).sum(-1) / math.log(a.shape[-1])
        CUR["ent"][li] = h.mean(-1).cpu().numpy()                        # (heads,)
        CUR["map"][li] = a.mean((0, 1)).cpu().numpy()                    # (image keys,)
    return out, w


mg.eager_attention_forward = capture

# ---- frames of episodes that have a video
sel = []
for pi, p in enumerate(sorted(glob.glob(str(RUN / "part*")))):
    f = np.load(os.path.join(p, "frames.npz"))
    info = json.load(open(os.path.join(p, "eval_info.json")))
    order = [(t["task_group"], i, bool(x)) for t in info["per_task"] for i, x in enumerate(t["metrics"]["successes"])]
    for e, (task, i, ok) in zip(list(dict.fromkeys(f["episode"].tolist())), order):
        v = f"{p}/videos/{task}_0/eval_episode_{i}.mp4"
        if os.path.exists(v):
            sel.append({"p": p, "pi": pi, "e": e, "task": task, "i": i, "ok": ok, "video": v,
                        "idx": np.where(f["episode"] == e)[0]})
print(f"{len(sel)} episodes with video, {sum(len(s['idx']) for s in sel)} frames, cameras {CAMS}", flush=True)

maps_all, ent_all, meta = [], [], []
t0 = time.time()
data = {"cams": CAMS, "layers": L, "episodes": []}
with torch.no_grad():
    cache = {}
    for n, s in enumerate(sel):
        if s["p"] not in cache:
            cache = {s["p"]: dict(np.load(os.path.join(s["p"], "frames.npz")))}
        f = cache[s["p"]]
        key = f"{s['task']}_{s['i']}"
        frames = []
        emaps = np.zeros((len(s["idx"]), L + 1, len(CAMS), 16, 16), np.uint8)
        for j, k in enumerate(s["idx"]):
            obs = {"observation.images." + c: torch.from_numpy(f["img_" + c][k]).float().permute(2, 0, 1)[None] / 255.0
                   for c in CAMS}
            obs["observation.state"] = torch.from_numpy(f["state"][k]).float()[None][..., S_E2M]
            task = str(f["task"][k])
            obs["task"] = [task]
            b = pre(obs)
            images, img_masks = policy._preprocess_images(b)
            states, state_masks = policy._prepare_memory_states(b)
            embs, pad, att = model.embed_prefix(images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK],
                                                states, state_masks)
            n_img_tok = pad.shape[1] - b[OBS_LANGUAGE_TOKENS].shape[1]
            per = n_img_tok // len(images)
            assert per == 256, per
            cleaned = task.strip().replace("_", " ").replace("\n", " ")
            n_ins = len(tok(f"Task: {cleaned},", add_special_tokens=True)["input_ids"])
            n_head = len(tok("Task:", add_special_tokens=True)["input_ids"])
            CUR.update(img=torch.arange(n_img_tok).to(dev), ins=torch.arange(n_img_tok + n_head, n_img_tok + n_ins - 1).to(dev),
                       ent=np.full((L, NH), np.nan, np.float32), map=np.zeros((L, n_img_tok), np.float32))
            lm.config._attn_implementation = "eager"
            lm.forward(inputs_embeds=embs, attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                       position_ids=torch.cumsum(pad, dim=1) - 1, use_cache=False)
            M = CUR["map"].reshape(L, len(CAMS), 16, 16)
            maps_all.append(M.astype(np.float16)); ent_all.append(CUR["ent"].copy())
            meta.append((s["task"], s["i"], int(f["step"][k])))
            # viewer: per layer (and the layer mean as index L), scaled by that frame's max over the 3 cameras
            Mm = np.concatenate([M, M.mean(0, keepdims=True)], 0)
            emaps[j] = np.clip(255 * Mm / Mm.reshape(L + 1, -1).max(-1)[:, None, None, None], 0, 255).astype(np.uint8)
            jpg = f"f/{key}_{j}.jpg"
            strip = np.concatenate([f["img_" + c][k] for c in CAMS], 1)[..., ::-1]
            cv2.imwrite(str(VIEW / jpg), strip, [cv2.IMWRITE_JPEG_QUALITY, 88])
            frames.append({"step": int(f["step"][k]), "jpg": jpg,
                           "ent": [round(float(x), 4) for x in np.nanmean(CUR["ent"], 1)],      # per layer, mean over heads
                           "ent_all": round(float(np.nanmean(CUR["ent"])), 4)})
        emaps.tofile(VIEW / f"f/{key}.bin")
        vlink = VIEW / f"v_{key}.mp4"
        if not os.path.lexists(vlink):
            os.symlink(os.path.relpath(s["video"], VIEW), vlink)
        data["episodes"].append({"key": key, "task": s["task"], "ep": s["i"], "ok": s["ok"], "instr": str(f["task"][s["idx"][0]]),
                                 "video": f"v_{key}.mp4", "bin": f"f/{key}.bin", "frames": frames})
        if n % 10 == 0:
            print(f"[{n + 1}/{len(sel)}] {time.time() - t0:.0f}s", flush=True)
np.savez(OUT / "maps.npz", maps=np.array(maps_all), ent=np.array(ent_all), cams=np.array(CAMS),
         meta=np.array(meta, dtype=object))
json.dump(data, open(VIEW / "data.json", "w"), ensure_ascii=False)
print(f"done {time.time() - t0:.0f}s -> {VIEW}", flush=True)
