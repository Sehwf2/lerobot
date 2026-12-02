"""Where in the image does the LEARNED risk score come from? Exact per-patch decomposition for the local viewer.

risk(t) = sum_{l,h} a_lh * (H_lh(t) - H_lh(t-1)) + c,   a = w / sd, c = b - a . mu   (frozen focus_risk_t2i_delta.json)
H_lh = t2i_H of focus_stage1.py = mean over instruction queries of the normalized entropy of the query's attention over
the image keys, = sum over image patches k of C_lh,k with C_lh,k = mean_q(-p_qk log p_qk) / log(#image keys).
So the risk splits exactly over patches: R_k(t) = sum_{l,h} a_lh * (C_lh,k(t) - C_lh,k(t-1)) and risk = sum_k R_k + c.
R_k > 0: the attention change at patch k pushed the risk up; < 0: down. The prefix is run exactly as focus_stage1.py
(state in the saved env order, as when the risk model was trained), so sum_k R_k + c reproduces the stage1-based score.
Writes per episode f/<key>.risk.bin (float32 (frames, 3 cams, 16, 16), zeros for the first inference) and adds
'risk' per frame (null for the first) and the constant to data.json of the attention viewer (attn_overlay.py first).
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g> vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/attn_risk_overlay.py [run_dir]
"""

import glob
import json
import math
import os
import sys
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
dev = "cuda"
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
VIEW = Path("eval_logs/focus_entropy/viewer_adaptive_steps/attn")
RM = json.load(open("eval_logs/focus_entropy/focus_risk_t2i_delta.json"))["model"]
A = (np.array(RM["w"]) / np.array(RM["sd"])).reshape(18, 8)
CONST = float(RM["b"] - (np.array(RM["w"]) / np.array(RM["sd"])) @ np.array(RM["mu"]))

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
CUR = {}
_orig = mg.eager_attention_forward


def capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = LAYER.get(id(module))
    if li is not None and "img" in CUR:
        a = w[0].float()[:, CUR["ins"]][:, :, CUR["img"]]
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
        c = (-(a * torch.log(a.clamp_min(1e-30)))).mean(1) / math.log(a.shape[-1])     # (heads, image keys)
        CUR["C"][li] = c.cpu().numpy()
    return out, w


mg.eager_attention_forward = capture

D = json.load(open(VIEW / "data.json"))
byk = {e["key"]: e for e in D["episodes"]}
# stage1-based score for the same frames (check)
s1 = np.load(RUN / "stage1.npz", allow_pickle=True)
T1 = s1["R"][:, list(s1["conds"]).index("orig"), list(s1["metrics"]).index("t2i_H")]
checks = []
off = 0
with torch.no_grad():
    for p in sorted(glob.glob(str(RUN / "part*"))):
        f = dict(np.load(os.path.join(p, "frames.npz")))
        info = json.load(open(os.path.join(p, "eval_info.json")))
        order = [(t["task_group"], i) for t in info["per_task"] for i in range(len(t["metrics"]["successes"]))]
        for e, (task, i) in zip(list(dict.fromkeys(f["episode"].tolist())), order):
            key = f"{task}_{i}"
            if key not in byk:
                continue
            idx = np.where(f["episode"] == e)[0]
            Cs = []
            for k in idx:
                obs = {"observation.images." + c: torch.from_numpy(f["img_" + c][k]).float().permute(2, 0, 1)[None] / 255.0
                       for c in CAMS}
                obs["observation.state"] = torch.from_numpy(f["state"][k]).float()[None]        # as focus_stage1.py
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
                CUR.update(img=torch.arange(n_img_tok).to(dev),
                           ins=torch.arange(n_img_tok + n_head, n_img_tok + n_ins - 1).to(dev),
                           C=np.zeros((L, NH, n_img_tok), np.float32))
                lm.config._attn_implementation = "eager"
                lm.forward(inputs_embeds=embs, attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                           position_ids=torch.cumsum(pad, dim=1) - 1, use_cache=False)
                Cs.append(CUR["C"].copy())
            Cs = np.array(Cs)                                                    # (frames, L, NH, 768)
            R = np.zeros((len(idx), len(CAMS) * 256), np.float32)
            ep = byk[key]
            for j in range(len(idx)):
                if j == 0:
                    ep["frames"][j]["risk"] = None
                    continue
                R[j] = np.einsum("lh,lhk->k", A, Cs[j] - Cs[j - 1])
                score = float(R[j].sum() + CONST)
                ep["frames"][j]["risk"] = round(score, 3)
                ref = float(((T1[off + idx[j]].reshape(-1) - T1[off + idx[j - 1]].reshape(-1) - np.array(RM["mu"]))
                             / np.array(RM["sd"])) @ np.array(RM["w"]) + RM["b"])
                checks.append((score, ref))
            R.reshape(len(idx), len(CAMS), 16, 16).tofile(VIEW / f"f/{key}.risk.bin")
            ep["riskbin"] = f"f/{key}.risk.bin"
        off += len(f["task"])
D["risk"] = {"const": round(CONST, 4), "thr": 1.4933}
json.dump(D, open(VIEW / "data.json", "w"), ensure_ascii=False)
c = np.array(checks)
print(f"{len(c)} scored frames; max |patch-sum score - stage1 score| = {np.abs(c[:, 0] - c[:, 1]).max():.2e}; "
      f"flagged (>= 1.4933) {np.mean(c[:, 0] >= 1.4933):.1%}", flush=True)
d = np.abs(c[:, 0] - c[:, 1])
print(f"|diff| median {np.median(d):.3f}, 95th pct {np.percentile(d, 95):.3f}; corr {np.corrcoef(c[:, 0], c[:, 1])[0, 1]:.4f}; "
      f"same flag decision {np.mean((c[:, 0] >= 1.4933) == (c[:, 1] >= 1.4933)):.1%}", flush=True)
