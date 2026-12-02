"""Stage 1 of the "VLM focus" study: does the image->text attention entropy of pi0.5's VLM measure focus?

Frames: raw observations saved by collect_robocasa.py (RoboCasa, pi0.5 RoboCasa checkpoint). For every frame the VLM
prefix is re-run under controlled manipulations and the attention of the PaliGemma LLM (18 layers x 8 heads, eager)
is summarized per layer / head:
  conditions  orig        unchanged
              paraphrase  same meaning, different wording (verb synonyms);  expected: ~no change
              wrong       instruction of a different task with the closest token length (same frame);
                                                                                   expected: entropy up if it measures focus
              generic     "Do the task." (uninformative);                          expected: up
              noise       Gaussian noise sigma 0.15 on every camera;               expected: up
              occlude     mid-gray box over the central 50% of both agent views;   expected: up
              blank       every camera mid-gray;                                   expected: up
  metrics (mean over the query tokens; entropies normalized by log(#keys), attention renormalized inside the key set)
    i2t_instr_H / i2t_instr_m   image queries -> instruction tokens: entropy / attention mass
    i2t_text_H  / i2t_text_m    image queries -> all text tokens (instruction + discretized state)
    t2i_H       / t2i_m         instruction queries -> image tokens: entropy / mass
The prompt is "Task: {instr}, State: {16 numbers};\\nAction: "; the instruction span = the instruction words only
(BOS, "Task:" and the comma excluded; token boundaries located by tokenizing prompt prefixes); "all text" = every valid
language token (instruction + discretized state + "Action:").
Output <out>/stage1.npz (metrics (frame, condition, layer, head)), summary.json, figures.
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g> vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/focus_stage1.py <dir with part*/frames.npz> [cuda|cpu] [max_frames]
"""

import glob
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies import make_pre_post_processors
from lerobot.policies.common.vla_utils import make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import PI05Policy, prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

ROOT = Path(sys.argv[1])
dev = sys.argv[2] if len(sys.argv) > 2 else "cuda"
MAXF = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
CONDS = ["orig", "paraphrase", "wrong", "generic", "noise", "occlude", "blank"]
if os.environ.get("FOCUS_CONDS"):                       # e.g. FOCUS_CONDS=orig: only the unmanipulated prefix
    CONDS = os.environ["FOCUS_CONDS"].split(",")
METRICS = ["i2t_instr_H", "i2t_instr_m", "i2t_text_H", "i2t_text_m", "t2i_H", "t2i_m"]

# ---- frames
F = {}
for f in sorted(glob.glob(str(ROOT / "part*" / "frames.npz"))) or [str(ROOT / "frames.npz")]:
    d = np.load(f)
    for k in d.files:
        F[k] = np.concatenate([F[k], d[k]]) if k in F else d[k]
n = min(len(F["task"]), MAXF)
rng = np.random.default_rng(0)
idx = np.sort(rng.permutation(len(F["task"]))[:n]) if n < len(F["task"]) else np.arange(n)
cams = sorted(k for k in F if k.startswith("img_"))
tasks = sorted(set(F["task"].tolist()))
print(f"{len(idx)} frames, {len(tasks)} distinct instructions, cameras {cams}", flush=True)

SYN = [(r"\bclose\b", "shut"), (r"\bClose\b", "Shut"), (r"\bopen\b", "pull open"), (r"\bOpen\b", "Pull open"),
       (r"\bpick\b", "grab"), (r"\bPick\b", "Grab"), (r"\bplace\b", "put"), (r"\bturn on\b", "switch on"),
       (r"\bTurn on\b", "Switch on"), (r"\bturn off\b", "switch off"), (r"\bTurn off\b", "Switch off"),
       (r"\bnavigate to\b", "go to"), (r"\bNavigate to\b", "Go to"), (r"\bslide\b", "push"), (r"\bSlide\b", "Push")]


def paraphrase(t):
    """verb synonyms only (no added words, so the instruction length stays about the same)"""
    s = t
    for a, b in SYN:
        s = re.sub(a, b, s)
    return s


def ntok(t):
    return len(tok(t, add_special_tokens=False)["input_ids"])


def wrong(t):
    """instruction of another task with the closest token length (length is a confound of normalized entropy)"""
    other = [x for x in tasks if x != t and x.split()[:2] != t.split()[:2]] or [x for x in tasks if x != t]
    if not other:
        return "Open the drawer."
    return min(other, key=lambda x: (abs(ntok(x) - ntok(t)), x))


# ---- model
cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
policy = PI05Policy.from_pretrained(MODEL, config=cfg).to(dev).eval()
pre, _ = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                  preprocessor_overrides={"device_processor": {"device": dev}})
tok = next(s.input_tokenizer for s in pre.steps if getattr(s, "input_tokenizer", None) is not None)
model = policy.model
lm = model.paligemma_with_expert.paligemma.model.language_model
LAYER = {id(l.self_attn): i for i, l in enumerate(lm.layers)}
L, NH = len(lm.layers), lm.config.num_attention_heads
CUR = {}
_orig = mg.eager_attention_forward


def ent(p):
    p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
    return -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(max(p.shape[-1], 2))


def capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
    li = LAYER.get(id(module))
    if li is not None and "img" in CUR:
        a = w[0].float()                                                    # (H, P, P)
        img, ins, txt = CUR["img"], CUR["ins"], CUR["txt"]
        ai = a[:, img]                                                      # image queries (H, Qi, P)
        at = a[:, ins]                                                      # instruction queries
        r = CUR["res"]
        r[0, li] = ent(ai[:, :, ins]).mean(-1)
        r[1, li] = ai[:, :, ins].sum(-1).mean(-1)
        r[2, li] = ent(ai[:, :, txt]).mean(-1)
        r[3, li] = ai[:, :, txt].sum(-1).mean(-1)
        r[4, li] = ent(at[:, :, img]).mean(-1)
        r[5, li] = at[:, :, img].sum(-1).mean(-1)
    return out, w


mg.eager_attention_forward = capture


def spans(task, P, n_img_tok, lang_valid):
    """token positions (in the prefix) of the instruction and of all text; prompt built as in Pi05PrepareStateTokenizer"""
    cleaned = task.strip().replace("_", " ").replace("\n", " ")
    n_ins = len(tok(f"Task: {cleaned},", add_special_tokens=True)["input_ids"])
    n_head = len(tok("Task:", add_special_tokens=True)["input_ids"])     # BOS + "Task:" (attention-sink prone)
    ins = torch.arange(n_img_tok + n_head, n_img_tok + n_ins - 1)        # instruction words only (no trailing comma)
    txt = torch.arange(n_img_tok, n_img_tok + lang_valid)
    return ins, txt


def frame_obs(i, cond):
    imgs = {}
    for c in cams:
        x = torch.from_numpy(F[c][i]).float().permute(2, 0, 1)[None] / 255.0
        if cond == "noise":
            x = (x + 0.15 * torch.randn(x.shape, generator=torch.Generator().manual_seed(int(i)))).clamp(0, 1)
        elif cond == "blank":
            x = torch.full_like(x, 0.5)
        elif cond == "occlude" and "agentview" in c:
            H, W = x.shape[-2:]
            x[..., H // 4: 3 * H // 4, W // 4: 3 * W // 4] = 0.5
        imgs["observation.images." + c[4:]] = x
    t = str(F["task"][i])
    t = {"paraphrase": paraphrase(t), "wrong": wrong(t), "generic": "Do the task."}.get(cond, t)
    return {**imgs, "observation.state": torch.from_numpy(F["state"][i]).float()[None], "task": [t]}, t


R = np.full((len(idx), len(CONDS), len(METRICS), L, NH), np.nan, np.float32)
t0 = time.time()
with torch.no_grad():
    for fi, i in enumerate(idx):
        for ci, cond in enumerate(CONDS):
            obs, t = frame_obs(i, cond)
            b = pre(obs)
            images, img_masks = policy._preprocess_images(b)
            states, state_masks = policy._prepare_memory_states(b)
            embs, pad, att = model.embed_prefix(images, img_masks, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK],
                                                states, state_masks)
            n_lang = b[OBS_LANGUAGE_TOKENS].shape[1]
            n_img_tok = pad.shape[1] - n_lang
            per = n_img_tok // len(images)
            img = torch.cat([torch.arange(c * per, (c + 1) * per) for c in range(len(images)) if bool(img_masks[c][0])])
            ins, txt = spans(t, pad.shape[1], n_img_tok, int(b[OBS_LANGUAGE_ATTENTION_MASK][0].sum()))
            CUR.update(img=img.to(dev), ins=ins.to(dev), txt=txt.to(dev), res=torch.full((len(METRICS), L, NH), float("nan")))
            lm.config._attn_implementation = "eager"
            lm.forward(inputs_embeds=embs, attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
                       position_ids=torch.cumsum(pad, dim=1) - 1, use_cache=False)
            R[fi, ci] = CUR["res"].numpy()
        if fi % 25 == 0:
            print(f"[{fi + 1}/{len(idx)}] {time.time() - t0:.0f}s", flush=True)
np.savez(ROOT / "stage1.npz", R=R, frames=idx, conds=np.array(CONDS), metrics=np.array(METRICS),
         task=F["task"][idx], episode=F["episode"][idx], step=F["step"][idx])

if len(CONDS) == 1:
    sys.exit(0)
# ---- summary: paired change vs orig, per metric, layer-averaged and per (layer, head)
summ = {"frames": int(len(idx)), "conds": CONDS, "metrics": METRICS, "change_vs_orig": {}}
for mi, m in enumerate(METRICS):
    base = R[:, 0, mi]
    summ["change_vs_orig"][m] = {}
    for ci, cond in enumerate(CONDS[1:], 1):
        d = R[:, ci, mi] - base                                             # (F, L, H)
        dm = np.nanmean(d, axis=(1, 2))                                     # per frame, all heads
        eff = np.nanmean(d, 0) / (np.nanstd(d, 0) + 1e-9)                   # per (L, H) paired effect size
        summ["change_vs_orig"][m][cond] = {
            "mean_delta_all_heads": round(float(np.nanmean(dm)), 4),
            "frac_frames_up": round(float(np.mean(dm > 0)), 3),
            "n_heads_effect_gt_1": int(np.sum(eff > 1)), "n_heads_effect_lt_-1": int(np.sum(eff < -1)),
            "orig_mean": round(float(np.nanmean(base)), 4)}
json.dump(summ, open(ROOT / "stage1_summary.json", "w"), indent=1)
print(json.dumps(summ["change_vs_orig"], indent=1))

INK, INK2 = "#1f2328", "#57606a"
for m in ("i2t_instr_H", "t2i_H"):
    mi = METRICS.index(m)
    fig, axes = plt.subplots(1, len(CONDS) - 1, figsize=(3.1 * (len(CONDS) - 1), 5.2), sharey=True)
    lim = np.nanpercentile(np.abs(np.nanmean(R[:, 1:, mi] - R[:, :1, mi], 0)), 98)
    for ax, (ci, cond) in zip(axes, list(enumerate(CONDS))[1:]):
        D = np.nanmean(R[:, ci, mi] - R[:, 0, mi], 0)
        im = ax.imshow(D, origin="lower", aspect="auto", cmap="RdBu_r", vmin=-lim, vmax=lim)
        ax.set_title(cond, fontsize=9, color=INK)
        ax.set_xlabel("head", color=INK2)
        ax.set_xticks(range(NH)); ax.tick_params(labelsize=6, colors=INK2)
    axes[0].set_ylabel("VLM layer", color=INK2)
    cb = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01)
    cb.set_label("entropy change vs orig (red = more diffuse)", color=INK2)
    fig.suptitle(f"{m}: mean paired change per layer x head under each manipulation ({len(idx)} RoboCasa frames)",
                 color=INK)
    fig.savefig(ROOT / f"stage1_{m}.png", dpi=140, facecolor="white", bbox_inches="tight")
    plt.close(fig)
