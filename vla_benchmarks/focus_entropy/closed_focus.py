"""Closed-loop RoboCasa test of the attention-entropy risk score: spend 10 denoising steps only when risky.

lerobot-eval of pi0.5 RoboCasa (model and env unchanged; state / action reorder as in collect_robocasa.py --reorder).
At every inference the VLM prefix forward (inside PI05Pytorch.sample_actions) is observed: for every VLM (layer, head)
the instruction-query -> image-key attention entropy t2i_H is computed exactly as in focus_stage1.py. Before the
denoising loop (euler_integrate) the step count for THIS inference is chosen:
  --focus_mode always10   10 steps (model default)
               always2    --cheap_steps steps (default 2)
               adaptive   10 steps if risk >= threshold else cheap; risk = frozen logistic score (train_focus_risk.py)
                          of the per-head change of t2i_H since the previous inference of the episode; threshold = 70th
                          percentile of that score over all consecutive inference pairs of the training runs (~30%
                          of inferences get 10 steps)
               random     10 steps with probability --budget (default 0.3), independent of the observation
  In adaptive / random the first inference of an episode uses 10 steps (no previous inference).
Per-inference log <output_dir>/focus_log.npz: episode, step, risk (nan if none), steps used.
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_focus.py --focus_mode adaptive \
  --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.device=cuda:0 --env.type=robocasa \
  --env.task=<tasks> "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 --eval.n_episodes=20 \
  --eval.use_async_envs=false --seed=4000 --output_dir=<dir>
"""

import atexit
import json
import math
import os
import sys

import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.scripts import lerobot_eval

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def _pop(name, default, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


MODE = _pop("--focus_mode", "adaptive")
CHEAP = _pop("--cheap_steps", 2, int)
BUDGET = _pop("--budget", 0.3, float)
assert MODE in ("always10", "always2", "adaptive", "random")
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
MODEL = json.load(open(os.path.join(ROOT, "eval_logs/focus_entropy/focus_risk_t2i_delta.json")))["model"]
THR = json.load(open(os.path.join(ROOT, "eval_logs/focus_entropy/focus_risk_threshold.json")))["threshold_top30"]
MU, SD, W, B = (np.array(MODEL["mu"]), np.array(MODEL["sd"]), np.array(MODEL["w"]), MODEL["b"])
STATE_ENV_TO_MODEL = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
ACTION_MODEL_TO_ENV = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
RNG = np.random.default_rng(12345)
ST = {"task": "", "episode": -1, "step": 0, "prev": None, "tok": None, "layers": None, "cur": None,
      "log": {"episode": [], "step": [], "risk": [], "steps": [], "ent": []}}
print(f"[focus] mode={MODE} cheap={CHEAP} budget={BUDGET} threshold={THR:.4f}", flush=True)


class _Pre:
    def __init__(self, pre):
        self._pre = pre
        ST["tok"] = next(s.input_tokenizer for s in pre.steps if getattr(s, "input_tokenizer", None) is not None)

    def __call__(self, obs):
        ST["task"] = obs["task"][0]
        ST["step"] += 1
        return self._pre({**obs, "observation.state": obs["observation.state"][..., STATE_ENV_TO_MODEL]})

    def __getattr__(self, n):
        return getattr(self._pre, n)


class _Post:
    def __init__(self, post):
        self._post = post

    def __call__(self, a):
        return self._post(a)[..., ACTION_MODEL_TO_ENV]

    def __getattr__(self, n):
        return getattr(self._post, n)


_orig_make = lerobot_eval.make_pre_post_processors
lerobot_eval.make_pre_post_processors = lambda *a, **k: (lambda pp: (_Pre(pp[0]), _Post(pp[1])))(_orig_make(*a, **k))

_orig_eager = mg.eager_attention_forward


def _capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    c = ST["cur"]
    if c is not None and ST["layers"] is not None:
        li = ST["layers"].get(id(module))
        if li is not None:
            p = w[0][:, c["ins"]][:, :, c["img"]].float()                 # (H, Q_instr, K_img)
            p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
            h = -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(max(p.shape[-1], 2))
            c["ent"][li] = h.mean(-1).cpu().numpy()
    return out, w


mg.eager_attention_forward = _capture
_orig_sample = mp.PI05Pytorch.sample_actions
_orig_euler = mp.euler_integrate


def sample_actions(self, images, img_masks, tokens, masks, *a, **k):
    if ST["layers"] is None:
        lm = self.paligemma_with_expert.paligemma.model.language_model
        ST["layers"] = {id(l.self_attn): i for i, l in enumerate(lm.layers)}
        ST["nl"], ST["nh"] = len(lm.layers), lm.config.num_attention_heads
    n_lang = tokens.shape[1]
    n_img_tok = sum(256 for _ in images)                                  # 256 tokens per camera slot (PaliGemma 224)
    img = torch.cat([torch.arange(c * 256, (c + 1) * 256) for c in range(len(images)) if bool(img_masks[c][0])])
    cleaned = ST["task"].strip().replace("_", " ").replace("\n", " ")
    tok = ST["tok"]
    n_ins = len(tok(f"Task: {cleaned},", add_special_tokens=True)["input_ids"])
    n_head = len(tok("Task:", add_special_tokens=True)["input_ids"])
    ins = torch.arange(n_img_tok + n_head, n_img_tok + n_ins - 1)
    ST["cur"] = {"img": img.to(tokens.device), "ins": ins.to(tokens.device),
                 "ent": np.full((ST["nl"], ST["nh"]), np.nan, np.float32)}
    return _orig_sample(self, images, img_masks, tokens, masks, *a, **k)


def euler_integrate(fn, noise, num_steps, **kw):
    c, ST["cur"] = ST["cur"], None                                        # prefix done; stop capturing (expert layers)
    ent = c["ent"].reshape(-1) if c is not None else None
    risk = np.nan
    first = ST["prev"] is None
    if ent is not None and not first and not np.isnan(ent).any():
        risk = float(((ent - ST["prev"] - MU) / SD) @ W + B)
    if MODE == "always10":
        steps = num_steps
    elif MODE == "always2":
        steps = CHEAP
    elif first:
        steps = num_steps
    elif MODE == "adaptive":
        steps = num_steps if risk >= THR else CHEAP
    else:
        steps = num_steps if RNG.random() < BUDGET else CHEAP
    if ent is not None:
        ST["prev"] = ent
    L = ST["log"]
    L["episode"].append(ST["episode"]); L["step"].append(ST["step"] - 1); L["risk"].append(risk); L["steps"].append(steps)
    L["ent"].append(ent if ent is not None else np.full(MU.shape, np.nan))
    return _orig_euler(fn, noise, steps, **kw)


mp.PI05Pytorch.sample_actions = sample_actions
mp.euler_integrate = euler_integrate
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    ST["step"] = 0
    ST["prev"] = None
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    L = ST["log"]
    if L["steps"]:
        np.savez(os.path.join(OUTDIR, "focus_log.npz"), **{k: np.array(v) for k, v in L.items()})
        s = np.array(L["steps"])
        print(f"[focus] {len(s)} inferences, 10-step fraction {np.mean(s >= 10):.3f}, mean steps {s.mean():.2f}", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
