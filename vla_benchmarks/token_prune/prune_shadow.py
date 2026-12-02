"""Stage-0 shadow measurement: entropy-gated image-token pruning in the pi0.5 VLM, on VLABench.

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base --nfe 10): the robot is driven by
the normal full chunk, so episodes are those of the base run. At every inference, with the SAME noise x0, the chunk is
recomputed with image tokens pruned after VLM layer DL (0-based; decision read from layer DL's attention):
  score    instruction-token queries -> image-token keys attention at layer DL, mean over heads and queries (768,)
  top<k>   keep the k% highest-score image tokens      rand<k>  keep a random k% (control)
From VLM layer DL+1 on, and in the action-expert layers with index > DL, the pruned tokens' key columns are masked to
-inf, i.e. nobody reads them any more == removing them from those layers (the compute a real design would save).
Also a full chunk with a second noise (natural sampling variability = yardstick).
Logged per inference: per-layer entropy of the instruction->image attention (two definitions), image attention mass,
score coverage of the top 25/50/75%, and the action error of every variant vs the full chunk:
  err   mean |a - a_full| over the first 10 (executed) actions x 7 dims, normalized space
  flip  share of the first 10 actions whose gripper command (post-processed a[6] >= 0.1) differs
Output <out>/prune_shadow.npz (rewritten every 25 inferences).
usage (VLABench venv, idle GPU, cwd = lerobot/):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/token_prune/prune_shadow.py --phase test --mode base --nfe 10 --episodes 3 --noise_seed 0 \
      --tasks select_poker --out eval_logs/vlabench/prune_shadow/t0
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

DL = int(os.environ.get("PRUNE_LAYER", "4"))
NIMG, NEXEC = 768, 10
KEEPS = (75, 50, 25)
VARIANTS = [f"{s}{k}" for k in KEEPS for s in ("top", "rand")] + ["noiseB"]
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), ".")
S = {"vlm": {}, "exp": {}, "sel": None, "keep": 1.0, "drop": None, "ins": None, "cap": None,
     "rng": np.random.default_rng(0), "rows": [], "episode": -1, "checked": False}
_orig_attn = mg.eager_attention_forward


def _attn(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    li, le = S["vlm"].get(id(module)), S["exp"].get(id(module))
    if S["drop"] is not None and attention_mask is not None and (
            (li is not None and li > DL) or (le is not None and le > DL)):
        attention_mask = attention_mask.clone()
        attention_mask[..., S["drop"]] = torch.finfo(attention_mask.dtype).min
    out, w = _orig_attn(module, query, key, value, attention_mask, scaling, dropout, **kw)
    if li is not None and S["ins"] is not None and (S["cap"] is not None or (li == DL and S["sel"])):
        a = w[0].float()[:, S["ins"]][:, :, :NIMG]                       # (heads, instruction queries, 768)
        mass = a.sum(-1)
        p = a / mass[..., None].clamp_min(1e-30)
        score = p.mean((0, 1))                                           # (768,), sums to 1
        if S["cap"] is not None:
            c = S["cap"]
            c["ent_head"][li] = float((-(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(NIMG)).mean())
            c["ent_score"][li] = float(-(score * torch.log(score.clamp_min(1e-30))).sum() / math.log(NIMG))
            c["mass"][li] = float(mass.mean())
            if li == DL:
                srt = torch.sort(score, descending=True).values.cumsum(0)
                c["cover"] = [float(srt[int(NIMG * k / 100) - 1]) for k in (25, 50, 75)]
                c["cam_share"] = score.reshape(3, 256).sum(-1).cpu().numpy()
        if li == DL and S["sel"]:
            n_drop = NIMG - int(round(NIMG * S["keep"]))
            if S["sel"] == "top":
                S["drop"] = torch.argsort(score)[:n_drop]
            else:
                S["drop"] = torch.as_tensor(S["rng"].permutation(NIMG)[:n_drop], device=score.device)
    return out, w


_orig_predict = actioncache.CachedPI05Sampler.predict_chunk


def _err(g, c, ref):
    post = g["post"]
    d = (c[0, :NEXEC].float() - ref[0, :NEXEC].float()).abs()
    gc = post(c.clone())[0, :NEXEC, 6].float() >= 0.1
    gr = post(ref.clone())[0, :NEXEC, 6].float() >= 0.1
    return float(d.mean()), float(d[:, :3].mean()), float(d[:, 3:6].mean()), float(d[:, 6].mean()), \
        float((gc != gr).float().mean())


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None, "shadow mode wraps the base sampler only"
    g = sys.modules["__main__"].__dict__
    m = self.model.paligemma_with_expert
    if not S["vlm"]:
        S["vlm"] = {id(l.self_attn): i for i, l in enumerate(m.paligemma.model.language_model.layers)}
        S["exp"] = {id(l.self_attn): i for i, l in enumerate(m.gemma_expert.model.layers)}
        mg.eager_attention_forward = _attn
    if len(g["agent"].log) == 0:
        S["episode"] += 1
    L = len(S["vlm"])
    n_tok = int(batch[OBS_LANGUAGE_ATTENTION_MASK][0].sum())            # BOS + words + "\n"
    S["ins"] = torch.arange(NIMG + 1, NIMG + max(n_tok - 1, 2), device=self.dev)
    shape = (1, self.H, self.mcfg.max_action_dim)
    x0 = self.model.sample_noise(shape, self.dev)                        # same RNG draw as the unwrapped base path
    S.update(sel=None, drop=None, cap={"ent_head": np.zeros(L), "ent_score": np.zeros(L), "mass": np.zeros(L)})
    out, st = _orig_predict(self, batch, noise=x0)                       # full chunk, controls the robot
    cap, S["cap"] = S["cap"], None
    if not S["checked"]:                                                 # sanity: keep 100% == full; keep 0% != full
        S.update(sel="top", keep=1.0, drop=None)
        e1 = _err(g, _orig_predict(self, batch, noise=x0)[0], out)[0]
        S.update(sel="top", keep=0.0, drop=None)
        e0 = _err(g, _orig_predict(self, batch, noise=x0)[0], out)[0]
        print(f"[prune] sanity: keep100 err {e1:.2e} (must be 0), keep0 err {e0:.4f} (must be large); "
              f"decide layer {DL}, {len(S['ins'])} instruction queries", flush=True)
        assert e1 < 1e-6 < e0
        S["checked"] = True
    errs = []
    for k in KEEPS:
        for sel in ("top", "rand"):
            S.update(sel=sel, keep=k / 100, drop=None)
            errs.append(_err(g, _orig_predict(self, batch, noise=x0)[0], out))
    S.update(sel=None, drop=None)
    gen = torch.Generator().manual_seed(len(S["rows"]) * 7919 + S["episode"])
    xB = torch.randn(shape, generator=gen).to(device=x0.device, dtype=x0.dtype)
    errs.append(_err(g, _orig_predict(self, batch, noise=xB)[0], out))
    S["rows"].append({"episode": S["episode"], "task": g["rec"]["task"], "ep_i": g["rec"]["episode"],
                      "idx": len(g["agent"].log), "err": np.array(errs, np.float32), **cap})
    if len(S["rows"]) % 25 == 0:
        dump()
        e = np.stack([r["err"] for r in S["rows"]])[:, :, 0].mean(0)
        print(f"[prune] {len(S['rows'])} inferences, mean err " + " ".join(f"{n}:{v:.3f}" for n, v in zip(VARIANTS, e)),
              flush=True)
    return out, st


def dump():
    R = S["rows"]
    if R:
        np.savez(os.path.join(OUT, "prune_shadow.npz"), variants=np.array(VARIANTS), decide_layer=DL,
                 err=np.stack([r["err"] for r in R]), episode=np.array([r["episode"] for r in R]),
                 task=np.array([r["task"] for r in R]), ep_i=np.array([r["ep_i"] for r in R]),
                 idx=np.array([r["idx"] for r in R]), ent_head=np.stack([r["ent_head"] for r in R]),
                 ent_score=np.stack([r["ent_score"] for r in R]), mass=np.stack([r["mass"] for r in R]),
                 cover=np.array([r["cover"] for r in R]), cam_share=np.stack([r["cam_share"] for r in R]))


actioncache.CachedPI05Sampler.predict_chunk = predict_chunk
sys.argv[0] = os.path.join(AC, "vlabench_eval.py")
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    dump()
    print(f"[prune] saved {len(S['rows'])} inferences", flush=True)
