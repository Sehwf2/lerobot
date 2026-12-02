"""Attention-guided camera masking for pi0.5 (shared by the offline check and the closed loop).

At VLM layer DECIDE_LAYER (0-based 3 = the 4th layer) the instruction-word queries' attention to the image tokens is
read (renormalized over the image keys, mean over queries and heads) and one camera is chosen to drop:
  share     the camera with the lowest attention share
  entropy   the camera whose within-camera attention entropy is highest (most spread out)
  left      always robot0_agentview_left (fixed control)
  random    a random camera (control)
  none      nothing is dropped (baseline)
From VLM layer DECIDE_LAYER + 1 on, and in the action expert's layers with the same index, the attention mask sets
that camera's 256 key columns to -inf, so no token (prefix or action) reads it any more. This is equivalent to
removing those tokens from the later layers (their own outputs are then never used), i.e. the compute a real
implementation would save. Layers 0..DECIDE_LAYER of the expert still see all three cameras (as their KV exist).
install(policy, mode) patches transformers' Gemma eager attention; state is per process (batch size 1).
"""

import math

import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

DECIDE_LAYER = 3
NCAM, PER = 3, 256
S = {"mode": "none", "vlm": {}, "exp": {}, "ins": None, "drop": None, "share": None, "ent": None, "rng": None,
     "log": []}
_orig = mg.eager_attention_forward


def _mask(attention_mask, cam):
    m = attention_mask.clone()
    m[..., cam * PER:(cam + 1) * PER] = torch.finfo(m.dtype).min
    return m


def _attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    li = S["vlm"].get(id(module))
    le = S["exp"].get(id(module))
    if S["drop"] is not None and attention_mask is not None and (
            (li is not None and li > DECIDE_LAYER) or (le is not None and le > DECIDE_LAYER)):
        attention_mask = _mask(attention_mask, S["drop"])
    out, w = _orig(module, query, key, value, attention_mask, scaling, dropout, **kw)
    if li == DECIDE_LAYER and S["ins"] is not None and S["mode"] != "none":
        a = w[0].float()[:, S["ins"]][:, :, :NCAM * PER]                         # (heads, instr queries, 768)
        a = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
        a = a.reshape(a.shape[0], a.shape[1], NCAM, PER)
        share = a.sum(-1).mean((0, 1))                                           # (cams,)
        p = a / a.sum(-1, keepdim=True).clamp_min(1e-30)
        ent = (-(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(PER)).mean((0, 1))
        S["share"], S["ent"] = share.cpu().numpy(), ent.cpu().numpy()
        mode = S["mode"]
        S["drop"] = int({"share": np.argmin(S["share"]), "entropy": np.argmax(S["ent"]), "left": 0,
                         "random": S["rng"].integers(NCAM)}[mode])
        S["log"].append((S["drop"], *S["share"].tolist(), *S["ent"].tolist()))
    return out, w


def install(policy, mode, seed=0):
    """Patch attention once; call begin(...) before every inference."""
    m = policy.model.paligemma_with_expert
    S["vlm"] = {id(l.self_attn): i for i, l in enumerate(m.paligemma.model.language_model.layers)}
    S["exp"] = {id(l.self_attn): i for i, l in enumerate(m.gemma_expert.model.layers)}
    S["mode"] = mode
    S["rng"] = np.random.default_rng(seed)
    mg.eager_attention_forward = _attn
    order = [k.split("observation.images.")[1] for k in policy.config.image_features]
    assert order[0] == "robot0_agentview_left", order                         # 'left' = camera slot 0


def begin(tokenizer, task, n_img_tok):
    """Set the instruction-query span for this inference and clear the previous decision."""
    cleaned = task.strip().replace("_", " ").replace("\n", " ")
    n_ins = len(tokenizer(f"Task: {cleaned},", add_special_tokens=True)["input_ids"])
    n_head = len(tokenizer("Task:", add_special_tokens=True)["input_ids"])
    S["ins"] = torch.arange(n_img_tok + n_head, n_img_tok + n_ins - 1)
    S["drop"] = None
