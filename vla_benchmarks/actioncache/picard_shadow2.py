"""Shadow measurement v2: like picard_shadow.py, but logs PER-STEP update changes and the change of the final action,
so that adaptive-K stopping rules can be compared offline (max over steps / late steps / final action / ParaDiGMS
per-step tolerance tau * t_j). Inits: zero and onestep only.
  dstep (inf, init, k, 10): rms over the 7 real dims of x_i^{k+1} - x_i^k for guesses i = 0..9 at iteration k
  dfin  (inf, init, k):     mean |x_10^k - x_10^{k-1}| over the first 10 actions x 7 dims (x_10^0 = the guess's
                            endpoint: a_hat for onestep, x_0 for zero)
  err   (inf, init, k):     mean |x_10^k - a_seq| over the first 10 actions x 7 dims
Output <out>/picard_shadow2.npz. Original description of the shadow setup follows.

Shadow measurement of Picard iteration (ParaDiGMS, arXiv 2305.16317) on VLABench with the pi0.5 VLABench model.

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base): the robot is controlled by the
normal sequential 10-step Euler chunk, so episodes / success are those of the base run. At every inference the same
x_0 is additionally integrated with Picard iteration (all 10 steps in one batch-10 expert forward per iteration) from
several initial guesses; the action error vs the sequential chunk after k = 1..10 iterations and the per-iteration
update change are logged. Same definitions as quant_scripts/picard_offline.py / picard_warmstart.py:
  zero           x_i^0 = x_0
  prev           line guess t_i x_0 + (1 - t_i) a_hat, a_hat = previous chunk of this episode shifted by 10 actions
  onestep        line guess with a_hat = x_0 - v(x_0, 1)  (+1 batch-1 forward)
  onestep_curve  onestep + the previous inference's deviation from its own straight line (shifted by 10 actions),
                 i.e. a curved guess (+1 batch-1 forward)
  oracle         line guess with a_hat = the sequential result (upper bound for straight-line guesses)
prev / onestep_curve need a previous inference in the episode; the first inference of an episode logs NaN for them.
Error = mean |a - a_seq| over the first 10 actions x 7 dims (normalized space).
Output <out>/picard_shadow.npz: err (inf, init, 10), conv (inf, init, 10), episode (inf,), idx_in_episode (inf,)
usage (VLABench venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/actioncache/picard_shadow.py --phase test --mode base --nfe 10 --episodes 5 --noise_seed 0 --out <dir>
"""

import atexit
import os
import runpy
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actioncache  # noqa: E402

from lerobot.policies.common.vla_utils import make_att_2d_masks  # noqa: E402
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d  # noqa: E402
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

INITS = ("zero", "onestep")
T, DT, NEXEC, AREAL = 10, 0.1, 10, 7
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), ".")
S = {"err": [], "dstep": [], "dfin": [], "ep": [], "idx": [], "episode": -1, "prev": None}

_orig_predict = actioncache.CachedPI05Sampler.predict_chunk


def _line(ts, x0, a_hat):
    X = x0.expand(T, -1, -1).clone()
    t = ts[:, None, None]
    X[:, :, :AREAL] = t * x0[:, :, :AREAL] + (1 - t) * a_hat[None, :, :AREAL]
    return X


def _shift(c):
    """chunk-axis shift by the executed actions (last row repeated); works for (H, D) and (T, H, D)."""
    return torch.cat([c[..., NEXEC:, :], c[..., -1:, :].expand(*c.shape[:-2], NEXEC, c.shape[-1])], -2)


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None, "shadow mode wraps the base sampler only"
    agent = sys.modules["__main__"].__dict__["agent"]
    if len(agent.log) == 0:                                   # first inference of a new episode
        S["episode"] += 1
        S["prev"] = None
    m, pol = self.model, self.policy
    shape = (1, self.H, self.mcfg.max_action_dim)
    x0 = m.sample_noise(shape, self.dev)                      # same RNG draw as the unwrapped base path
    out, st = _orig_predict(self, batch, noise=x0)            # sequential chunk, controls the robot
    # ---- shadow: sequential trajectory (for deviations) and Picard from several guesses
    ts = torch.tensor([1.0 - i / T for i in range(T)], dtype=torch.float32, device=self.dev)
    images, img_masks = pol._preprocess_images(batch)
    states, state_masks = pol._prepare_memory_states(batch)
    embs, pad, att = m.embed_prefix(images, img_masks, batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK],
                                    states, state_masks)
    embs, pad, att = embs.expand(T, -1, -1).contiguous(), pad.expand(T, -1), att.expand(T, -1)
    m.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = m.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad, att)),
        position_ids=torch.cumsum(pad, dim=1) - 1, past_key_values=None, inputs_embeds=[embs, None], use_cache=True)
    pad1, pkv1 = pad[:1], [None]
    # sequential trajectory x_0..x_10 with batch 1 (bit-identical to the control path is not needed; it is the reference)
    traj, x = [x0], x0
    _, pkv1 = m.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(make_att_2d_masks(pad1, att[:1])),
        position_ids=torch.cumsum(pad1, dim=1) - 1, past_key_values=None, inputs_embeds=[embs[:1], None], use_cache=True)
    for i in range(T):
        v = m.denoise_step(prefix_pad_masks=pad1, past_key_values=pkv1, x_t=x, timestep=ts[i:i + 1])
        if i == 0:
            v0 = v
        x = x - DT * v
        traj.append(x)
    traj = torch.cat(traj, 0)                                 # (11, H, D)
    seq = traj[-1]
    ref = seq[:NEXEC, :AREAL].float()
    line_self = _line(ts, x0, seq)                            # straight line through this trajectory's endpoints
    dev_self = traj[:T] - line_self                           # curvature of this inference's path
    a_hat = (x0 - v0)[0]
    g = {"zero": (x0.expand(T, -1, -1).clone(), x0[0]), "onestep": (_line(ts, x0, a_hat), a_hat)}
    E = np.full((len(INITS), T), np.nan, np.float32)
    D = np.full((len(INITS), T, T), np.nan, np.float32)
    F = np.full((len(INITS), T), np.nan, np.float32)
    for j, name in enumerate(INITS):
        X, last = g[name]
        last = last[:NEXEC, :AREAL].float()
        for k in range(T):
            V = m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=X, timestep=ts)
            cum = x0 - DT * torch.cumsum(V, 0)
            Xn = torch.cat([x0, cum[:-1]], 0)
            D[j, k] = (Xn - X)[:, :, :AREAL].float().pow(2).mean((1, 2)).sqrt().cpu().numpy()
            out10 = cum[-1, :NEXEC, :AREAL].float()
            F[j, k] = float((out10 - last).abs().mean())
            E[j, k] = float((out10 - ref).abs().mean())
            X, last = Xn, out10
    S["err"].append(E)
    S["dstep"].append(D)
    S["dfin"].append(F)
    S["ep"].append(S["episode"])
    S["idx"].append(len(agent.log))
    S["prev"] = (seq, dev_self)
    if len(S["err"]) % 100 == 0:
        e = np.nanmean(np.stack(S["err"]), 0)
        print(f"[picard] {len(S['err'])} inferences, mean err at k=1,2,3: "
              + " | ".join(f"{n}: {e[j, 0]:.3f} {e[j, 1]:.3f} {e[j, 2]:.3f}" for j, n in enumerate(INITS)), flush=True)
    return out, st


actioncache.CachedPI05Sampler.predict_chunk = predict_chunk


@atexit.register
def _dump():
    if S["err"]:
        np.savez(os.path.join(OUT, "picard_shadow2.npz"), err=np.stack(S["err"]), dstep=np.stack(S["dstep"]),
                 dfin=np.stack(S["dfin"]),
                 episode=np.array(S["ep"]), idx_in_episode=np.array(S["idx"]), inits=np.array(INITS))
        print(f"[picard] saved {len(S['err'])} inferences", flush=True)


sys.argv[0] = os.path.join(HERE, "vlabench_eval.py")
runpy.run_path(sys.argv[0], run_name="__main__")
