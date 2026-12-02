"""Hybrid closed loop: cheap by default, re-infer with RTC only when the attention-entropy risk is high.

Regular inference (previous chunk fully executed): --steps_normal (2) denoising steps, risk from the VLM prefix
(closed_replan.py). If risky: execute only --first_short (3) actions of this chunk (~ the actions a real robot would
execute while the next inference runs), then re-infer on the current images with --steps_risky (10) steps and RTC
guidance toward the unexecuted leftover (closed_replan_rtc.py, horizon --guide_h, delay 0). A re-inferred chunk is
checked again: still risky -> execute --short (10) actions and re-infer again; else execute it to the end and return to
regular mode. Not risky -> the whole chunk is executed.
  --replan_mode base (never risky) | adaptive (risk >= threshold) | random (risky with probability --budget)
Per-inference log <output_dir>/replan_log.npz: episode, step, risk, short (risky decision), reinfer, steps.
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
STEPS_N = _pop("--steps_normal", 2, int)
STEPS_R = _pop("--steps_risky", 10, int)
FIRST = _pop("--first_short", 3, int)
RTC = _pop("--rtc", 1, int)
MAXG = _pop("--max_guidance", 10.0, float)
GUIDE_H = _pop("--guide_h", 10, int)            # guided part of the leftover (weights 1 -> 0 over it, 0 after)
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
      "log": {"episode": [], "step": [], "risk": [], "short": [], "reinfer": [], "steps": []}, "reinfer": False,
      "short_n": None}
print(f"[hybrid] mode={MODE} steps normal/risky={STEPS_N}/{STEPS_R} first_short={FIRST} short={SHORT} budget={BUDGET} rtc={RTC} max_guidance={MAXG} "
      f"guide_h={GUIDE_H} threshold={THR:.4f}", flush=True)
ST["left"] = None
ST["cont"] = []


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
    re = ST["reinfer"]
    steps = STEPS_R if re else STEPS_N
    ST["short"] = short
    ST["short_n"] = (SHORT if re else FIRST) if short else None
    if ent is not None:
        ST["hist"].append((now, ent))
    L = ST["log"]
    L["episode"].append(ST["episode"]); L["step"].append(now); L["risk"].append(risk); L["short"].append(short)
    L["reinfer"].append(re); L["steps"].append(steps)
    return _orig_euler(fn, noise, steps, **kw)


def select_action(self, batch):
    if RTC and getattr(self.config, "rtc_config", None) is None:
        from lerobot.policies.rtc.configuration_rtc import RTCConfig
        self.config.rtc_config = RTCConfig(enabled=True, mode="guided", max_guidance_weight=MAXG)
        self.init_rtc_processor()
    if len(self._action_queue) == 0:
        left = ST["left"]
        kw = {}
        if RTC and left is not None:
            kw = {"inference_delay": 0, "prev_chunk_left_over": left,
                  "execution_horizon": int(min(GUIDE_H, left.shape[1]))}
        with torch.inference_mode(False), torch.no_grad():
            chunk = self.predict_action_chunk(batch, **kw)[:, : self.config.n_action_steps]
        if left is not None:                                              # continuity: new chunk vs old leftover
            n = min(10, left.shape[1])
            ST["cont"].append(float((chunk[:, :n].float() - left[:, :n].float()).abs().mean()))
        self._action_queue.extend(chunk.transpose(0, 1))
        ST["left"] = None
        ST["reinfer"] = False
        if ST["short_n"]:                                                 # execute short_n actions, keep the rest
            rest = []
            while len(self._action_queue) > ST["short_n"]:
                rest.append(self._action_queue.pop())
            ST["left"] = torch.stack(rest[::-1], 1) if rest else None    # (B, T_left, D) for RTC
            ST["reinfer"] = True
    return self._action_queue.popleft()


mp.PI05Policy.select_action = select_action
mp.PI05Pytorch.sample_actions = sample_actions
mp.euler_integrate = euler_integrate
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["episode"] += 1
    ST["step"] = 0
    ST["hist"] = []
    ST["short"] = False
    ST["left"] = None
    ST["reinfer"] = False
    ST["short_n"] = None
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    L = ST["log"]
    if L["short"]:
        np.savez(os.path.join(OUTDIR, "replan_log.npz"), **{k: np.array(v) for k, v in L.items()})
        s = np.array(L["short"])
        r = np.array(L["reinfer"]); st = np.array(L["steps"])
        print(f"[hybrid] {len(s)} inferences, risky fraction {s.mean():.3f}, re-inference fraction {r.mean():.3f}, "
              f"mean steps {st.mean():.2f}", flush=True)
        if ST["cont"]:
            np.save(os.path.join(OUTDIR, "continuity.npy"), np.array(ST["cont"]))
            print(f"[replan] continuity |new - leftover| (first 10 actions): mean {np.mean(ST['cont']):.4f} "
                  f"over {len(ST['cont'])} re-inferences", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
