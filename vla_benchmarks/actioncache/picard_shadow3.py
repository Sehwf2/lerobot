"""Shadow measurement v3 for the CHARACTER of Picard errors on VLABench (why K=4 halves the closed-loop SR although
its mean action error, 0.03, is below the noise-seed-to-noise-seed difference).

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base): the robot is controlled by the
sequential 10-step chunk (same noise draw as the base run). Per inference it stores full action chunks (50 x 7),
normalized (model output) and post-processed (absolute targets the robot receives):
  seq       sequential 10-step chunk (controls the robot)
  alt       sequential chunk from a DIFFERENT noise (separate generator, global RNG untouched): natural variability
  ahat      onestep estimate x_0 - v(x_0, 1)
  pk        Picard onestep after k = 1..10 iterations (pk[k-1]), computed with exactly the closed-loop code path of
            picard_closed.py (batch-1 prefix KV expanded to batch 10)
  z10       Picard zero-init after 10 iterations (must equal seq up to batch-10 bf16 numerics: implementation check)
Output <out>/picard_shadow3.npz: n_* (inf, ..., 50, 7) normalized, p_* post-processed, episode, idx_in_episode.
usage (VLABench venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/actioncache/picard_shadow3.py --phase test --mode base --nfe 10 --episodes 5 --tasks <t> --out <dir>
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

from transformers import DynamicCache  # noqa: E402

T, DT, AREAL = 10, 0.1, 7
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), ".")
NAMES = ("seq", "alt", "ahat", "pk", "z10")
S = {**{f"n_{k}": [] for k in NAMES}, **{f"p_{k}": [] for k in NAMES}, "ep": [], "idx": [], "episode": -1}
_orig_predict = actioncache.CachedPI05Sampler.predict_chunk
GEN = {}


def picard(m, pad, pkv, x0, ts, X, iters):
    """closed-loop code path (picard_closed.py); returns the x_10 chunk after every iteration (iters, H, D)."""
    padB = pad.expand(T, -1)
    pkvB = DynamicCache(tuple((k.expand(T, -1, -1, -1).contiguous(), v.expand(T, -1, -1, -1).contiguous(), sw)
                              for k, v, sw in pkv))
    outs = []
    for _ in range(iters):
        V = m.denoise_step(prefix_pad_masks=padB, past_key_values=pkvB, x_t=X, timestep=ts)
        cum = x0 - DT * torch.cumsum(V, 0)
        X = torch.cat([x0, cum[:-1]], 0)
        outs.append(cum[-1])
    return torch.stack(outs)


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None
    g = sys.modules["__main__"].__dict__
    agent, post = g["agent"], g["post"]
    if len(agent.log) == 0:
        S["episode"] += 1
    m = self.model
    shape = (1, self.H, self.mcfg.max_action_dim)
    x0 = m.sample_noise(shape, self.dev)                     # same global-RNG draw as the base run
    out, st = _orig_predict(self, batch, noise=x0)           # sequential chunk, controls the robot
    nA = out.shape[-1]
    pad, pkv, _ = self._prefix(batch, actioncache.StepTimes())
    ts = torch.tensor([1.0 - i / T for i in range(T)], dtype=torch.float32, device=self.dev)
    if "g" not in GEN:
        GEN["g"] = torch.Generator(device=self.dev).manual_seed(12345)
    xa = torch.randn(shape, device=self.dev, generator=GEN["g"])
    alt, _ = self._euler(pad, pkv, xa, 0, T)
    v0 = m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x0, timestep=ts[:1])
    ahat = x0 - v0
    X = x0.expand(T, -1, -1).clone()
    X[:, :, :AREAL] = ts[:, None, None] * x0[:, :, :AREAL] + (1 - ts[:, None, None]) * ahat[:, :, :AREAL]
    pk = picard(m, pad, pkv, x0, ts, X, T)                   # (10, H, D)
    z10 = picard(m, pad, pkv, x0, ts, x0.expand(T, -1, -1).clone(), T)[-1:]
    chunks = {"seq": out, "alt": alt[:, :, :nA], "ahat": ahat[:, :, :nA], "pk": pk[:, :, :nA], "z10": z10[:, :, :nA]}
    for k, c in chunks.items():
        S[f"n_{k}"].append(c.float().cpu().numpy().astype(np.float32))
        S[f"p_{k}"].append(np.stack([post(c[i:i + 1])[0].float().cpu().numpy() for i in range(c.shape[0])]))
    S["ep"].append(S["episode"])
    S["idx"].append(len(agent.log))
    if len(S["ep"]) % 100 == 0:
        print(f"[shadow3] {len(S['ep'])} inferences", flush=True)
    return out, st


actioncache.CachedPI05Sampler.predict_chunk = predict_chunk


@atexit.register
def _dump():
    if S["ep"]:
        arrs = {k: np.stack(v) for k, v in S.items() if k.startswith(("n_", "p_"))}
        np.savez(os.path.join(OUT, "picard_shadow3.npz"), episode=np.array(S["ep"]),
                 idx_in_episode=np.array(S["idx"]), **arrs)
        print(f"[shadow3] saved {len(S['ep'])} inferences", flush=True)


sys.argv[0] = os.path.join(HERE, "vlabench_eval.py")
runpy.run_path(sys.argv[0], run_name="__main__")
