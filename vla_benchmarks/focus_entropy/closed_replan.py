"""Closed-loop RoboCasa test: when the attention-entropy risk is high, execute only a few actions and re-infer.

lerobot-eval of pi0.5 RoboCasa (model / env unchanged; state-action reorder as in collect_robocasa.py --reorder), all
inferences with --steps denoising steps (default 2; 2 vs 10 made no SR difference on seed 4000, closed_seed4000).
At every inference the instruction-query -> image-key attention entropy of every VLM (layer, head) is read from the
prefix forward (as in focus_stage1.py). Risk = frozen logistic score (train_focus_risk.py) of the per-head change since
the latest earlier inference of the episode that is >= 50 env steps older (the training interval: chunks of 50 were
executed during training data collection); no such inference -> no risk.
  --replan_mode base      execute all n_action_steps (50) actions of every chunk
                adaptive  if risk >= threshold (70th pct of the training score distribution) execute only --short (10)
                          actions, then re-infer on the current images
                random    execute only --short actions with probability --budget (0.3), else all
                always    execute only --short actions every time
Per-inference log <output_dir>/replan_log.npz: episode, step, risk, short (bool).
usage: as closed_focus.py, with --replan_mode instead of --focus_mode.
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


MODE = _pop("--replan_mode", "adaptive")
STEPS = _pop("--steps", 2, int)
SHORT = _pop("--short", 10, int)
BUDGET = _pop("--budget", 0.3, float)
GAP = 50
assert MODE in ("base", "adaptive", "random", "always")
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
MODEL = json.load(open(os.path.join(ROOT, "eval_logs/focus_entropy/focus_risk_t2i_delta.json")))["model"]
THR = json.load(open(os.path.join(ROOT, "eval_logs/focus_entropy/focus_risk_threshold.json")))["threshold_top30"]
MU, SD, W, B = (np.array(MODEL["mu"]), np.array(MODEL["sd"]), np.array(MODEL["w"]), MODEL["b"])
STATE_ENV_TO_MODEL = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
ACTION_MODEL_TO_ENV = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
RNG = np.random.default_rng(12345)
ST = {"task": "", "episode": -1, "step": 0, "hist": [], "tok": None, "layers": None, "cur": None, "short": False,
      "log": {"episode": [], "step": [], "risk": [], "short": []}}
print(f"[replan] mode={MODE} steps={STEPS} short={SHORT} budget={BUDGET} threshold={THR:.4f}", flush=True)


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
    now = ST["step"] - 1
    ref = [e for (t, e) in ST["hist"] if t <= now - GAP]
    risk = np.nan
    if ent is not None and ref and not np.isnan(ent).any():
        risk = float(((ent - ref[-1] - MU) / SD) @ W + B)
    if MODE == "base":
        short = False
    elif MODE == "always":
        short = True
    elif MODE == "adaptive":
        short = bool(not np.isnan(risk) and risk >= THR)
    else:
        short = bool(RNG.random() < BUDGET)
    ST["short"] = short
    if ent is not None:
        ST["hist"].append((now, ent))
    L = ST["log"]
    L["episode"].append(ST["episode"]); L["step"].append(now); L["risk"].append(risk); L["short"].append(short)
    return _orig_euler(fn, noise, STEPS, **kw)


_orig_select = mp.PI05Policy.select_action


def select_action(self, batch):
    refill = len(self._action_queue) == 0
    a = _orig_select(self, batch)
    if refill and ST["short"]:                                            # keep SHORT actions of this chunk in total
        while len(self._action_queue) > SHORT - 1:
            self._action_queue.pop()
    return a


mp.PI05Policy.select_action = select_action
mp.PI05Pytorch.sample_actions = sample_actions
mp.euler_integrate = euler_integrate
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    ST["step"] = 0
    ST["hist"] = []
    ST["short"] = False
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    L = ST["log"]
    if L["short"]:
        np.savez(os.path.join(OUTDIR, "replan_log.npz"), **{k: np.array(v) for k, v in L.items()})
        s = np.array(L["short"])
        print(f"[replan] {len(s)} inferences, short fraction {s.mean():.3f}", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
