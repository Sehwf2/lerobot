"""Attention entropy of the pi0.5 ACTION EXPERT on VLABench: action queries -> prefix keys and action -> action keys.

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base --nfe 10); nothing is modified,
the attention of the normal denoising passes is only read. Prefix = 768 image tokens (3 cameras x 256) + n_tok text
tokens (BOS + task + "\n"; padded text keys are masked and get 0 attention). Suffix = H action tokens (H = chunk length of the checkpoint; 10 for pi05_vlabench_primitive).
Per inference, per denoising step (0 = pure noise ... 9 = last), per expert layer:
  mass_img / mass_txt / mass_act   share of an action query's attention on image / text / action keys (sum = 1)
  ent_a2a    entropy over the H action keys (renormalized inside the group), / log H
  ent_a2p    entropy over the valid prefix keys (image + text, renormalized), / log(768 + n_tok)
  ent_a2img  entropy over the 768 image keys (renormalized), / log 768
  ent_a2txt  entropy over the n_tok text keys (renormalized), / log n_tok
  ent_all    entropy over all valid keys, / log(768 + n_tok + H)
  cam        share of the image attention per camera (3)
All entropies are computed per (head, action query) and then averaged: stored per head (mean over the H queries) and,
for ent_a2a / ent_a2p / mass_act, per action position (mean over heads). 1 = uniform, 0 = one key.
Output <out>/ae_attn_entropy.npz (rewritten every 25 inferences).
usage (VLABench venv, idle GPU, cwd = lerobot/):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/token_prune/ae_attn_entropy.py --phase test --mode base --nfe 10 --episodes 3 --noise_seed 0 \
      --tasks select_poker --out eval_logs/vlabench/ae_attn_entropy/t0
"""

import math
import os
import runpy
import sys

import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

HERE = os.path.dirname(os.path.abspath(__file__))
AC = os.path.join(os.path.dirname(HERE), "actioncache")
sys.path.insert(0, AC)
import actioncache  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK  # noqa: E402

NIMG, NFE = 768, 10
HEADM = ("mass_img", "mass_txt", "mass_act", "ent_a2a", "ent_a2p", "ent_a2img", "ent_a2txt", "ent_all")
POSM = ("ent_a2a", "ent_a2p", "mass_act")
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), ".")
S = {"exp": {}, "cap": None, "step": 0, "ntok": 0, "rows": [], "episode": -1, "checked": False}
_orig_attn = mg.eager_attention_forward


def _ent(p, n):
    """p (..., keys) non-negative; entropy of p renormalized over the last dim, / log n."""
    q = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
    return -(q * torch.log(q.clamp_min(1e-30))).sum(-1) / math.log(n)


def _attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_attn(module, query, key, value, attention_mask, scaling, dropout, **kw)
    le = S["exp"].get(id(module))
    c = S["cap"]
    if le is not None and c is not None and S["step"] < NFE:
        p = w[0].float()                                                # (heads, H action queries, prefix + H)
        nt, st, H = S["ntok"], S["step"], S["H"]
        assert p.shape[1] == H and p.shape[2] > NIMG + H, p.shape
        img, txt, act = p[..., :NIMG], p[..., NIMG:NIMG + nt], p[..., -H:]
        pad = p[..., NIMG + nt:-H].sum(-1)
        if not S["checked"]:
            print(f"[ae] attention {tuple(p.shape)}: heads x action queries x (768 image + "
                  f"{p.shape[2] - NIMG - H} text slots, {nt} valid + {H} action); attention on padded text keys "
                  f"{float(pad.max()):.1e} (must be 0), row sum {float(p.sum(-1).mean()):.4f}", flush=True)
            assert float(pad.max()) < 1e-4 and abs(float(p.sum(-1).mean()) - 1) < 1e-2
            S["checked"] = True
        v = {"mass_img": img.sum(-1), "mass_txt": txt.sum(-1), "mass_act": act.sum(-1),
             "ent_a2a": _ent(act, H), "ent_a2p": _ent(p[..., :NIMG + nt], NIMG + nt), "ent_a2img": _ent(img, NIMG),
             "ent_a2txt": _ent(txt, nt), "ent_all": _ent(torch.cat([p[..., :NIMG + nt], act], -1), NIMG + nt + H)}
        for i, k in enumerate(HEADM):
            c["head"][st, le, :, i] = v[k].mean(1).cpu().numpy()        # (heads,)
        for i, k in enumerate(POSM):
            c["pos"][st, le, :, i] = v[k].mean(0).cpu().numpy()         # (H,)
        cam = img.reshape(*img.shape[:2], 3, 256).sum(-1)
        c["cam"][st, le] = (cam / cam.sum(-1, keepdim=True).clamp_min(1e-30)).mean((0, 1)).cpu().numpy()
        if le == len(S["exp"]) - 1:
            S["step"] += 1
    return out, w


_orig_predict = actioncache.CachedPI05Sampler.predict_chunk


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    g = sys.modules["__main__"].__dict__
    m = self.model.paligemma_with_expert
    if not S["exp"]:
        S["exp"] = {id(l.self_attn): i for i, l in enumerate(m.gemma_expert.model.layers)}
        S["nh"] = m.gemma_expert.config.num_attention_heads
        mg.eager_attention_forward = _attn
    if len(g["agent"].log) == 0:
        S["episode"] += 1
    L, NH, H = len(S["exp"]), S["nh"], self.H
    S["H"] = H
    S["ntok"] = int(batch[OBS_LANGUAGE_ATTENTION_MASK][0].sum())
    S["step"] = 0
    S["cap"] = {"head": np.zeros((NFE, L, NH, len(HEADM)), np.float32),
                "pos": np.zeros((NFE, L, H, len(POSM)), np.float32), "cam": np.zeros((NFE, L, 3), np.float32)}
    out, st = _orig_predict(self, batch, noise=noise)
    cap, S["cap"] = S["cap"], None
    assert S["step"] == NFE, f"captured {S['step']} denoising steps, expected {NFE}"
    S["rows"].append({"episode": S["episode"], "task": g["rec"]["task"], "ep_i": g["rec"]["episode"],
                      "idx": len(g["agent"].log), "ntok": S["ntok"], **cap})
    if len(S["rows"]) % 25 == 0:
        dump()
        h = np.stack([r["head"] for r in S["rows"]]).mean((0, 2, 3))    # (layers, metrics)
        print(f"[ae] {len(S['rows'])} inferences, mean over steps/layers/heads: "
              + " ".join(f"{k}:{x:.3f}" for k, x in zip(HEADM, h.mean(0))), flush=True)
    return out, st


def dump():
    R = S["rows"]
    if R:
        np.savez(os.path.join(OUT, "ae_attn_entropy.npz"), head_metrics=np.array(HEADM), pos_metrics=np.array(POSM),
                 head=np.stack([r["head"] for r in R]).astype(np.float16),
                 pos=np.stack([r["pos"] for r in R]).astype(np.float16), cam=np.stack([r["cam"] for r in R]),
                 episode=np.array([r["episode"] for r in R]), task=np.array([r["task"] for r in R]),
                 ep_i=np.array([r["ep_i"] for r in R]), idx=np.array([r["idx"] for r in R]),
                 ntok=np.array([r["ntok"] for r in R]))


actioncache.CachedPI05Sampler.predict_chunk = predict_chunk
sys.argv[0] = os.path.join(AC, "vlabench_eval.py")
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    dump()
    print(f"[ae] saved {len(S['rows'])} inferences", flush=True)
