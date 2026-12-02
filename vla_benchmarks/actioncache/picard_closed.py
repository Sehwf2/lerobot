"""Closed-loop VLABench evaluation of pi0.5 whose action chunk comes from Picard iteration (ParaDiGMS) instead of the
sequential 10-step Euler loop. Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base);
only CachedPI05Sampler.predict_chunk is replaced at runtime.

Per inference: VLM prefix (batch 1, as base) -> x_0 = sample_noise (same RNG draw as base) ->
  init  zero     x_i^0 = x_0
        onestep  v_0 = v(x_0, 1) (batch-1 forward), a_hat = x_0 - v_0, x_i^0 = t_i x_0 + (1 - t_i) a_hat on the 7 real
                 action dims (padded dims keep x_0)
  then K Picard iterations, each ONE batch-10 expert forward over t_i = 1 - i/10 sharing the prefix KV:
        x_{i+1} = x_0 - 0.1 * sum_{j<=i} v(x_j, t_j); the chunk is x_10 after iteration K.
K = 10 with init zero reproduces the sequential sampler (up to batch-10 bf16 numerics).
Extra flags (stripped before vlabench_eval.py parses argv): --picard_init {zero,onestep} (default onestep),
--picard_k K (default 4). Logged per inference: nfe = forwards in sequence (1 + K for onestep), head = expert ms.
Adaptive K (--picard_adaptive_thr THR > 0): run --picard_k_easy iterations (default 2); score = rms over the 7 real
dims of the update of guess x_i (i = --picard_score_step, default 4, t = 0.6) in the last of those iterations
(= dstep in picard_shadow2.py); if score > THR run more iterations up to --picard_k (hard). THR 0.0131 = median of
that score in eval_logs/vlabench/picard_shadow2 (onestep, 792 inferences of test episodes 0-4 x 10 tasks).
usage (VLABench venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/actioncache/picard_closed.py --picard_init onestep --picard_k 4 \
      --phase test --mode base --nfe 10 --noise_seed 0 --out eval_logs/vlabench/picard_closed/onestep_K4
"""

import os
import runpy
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actioncache  # noqa: E402

from transformers import DynamicCache  # noqa: E402


def _pop_flag(name, default, cast):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


INIT = _pop_flag("--picard_init", "onestep", str)
K = _pop_flag("--picard_k", 4, int)
THR = _pop_flag("--picard_adaptive_thr", 0.0, float)
K_EASY = _pop_flag("--picard_k_easy", 2, int)
SCORE_STEP = _pop_flag("--picard_score_step", 4, int)
assert INIT in ("zero", "onestep") and 1 <= K <= 10
T, DT, AREAL = 10, 0.1, 7
print(f"[picard] closed loop: init={INIT} K={K}" + (f" adaptive: K_easy={K_EASY} thr={THR} score_step={SCORE_STEP}" if THR > 0 else ""), flush=True)
CHECKED = []


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None, "picard mode wraps the base sampler only"
    st = actioncache.StepTimes()
    pad, pkv, _ = self._prefix(batch, st)
    m = self.model
    t0 = self._t()
    x0 = m.sample_noise((1, self.H, self.mcfg.max_action_dim), self.dev)
    ts = torch.tensor([1.0 - i / T for i in range(T)], dtype=torch.float32, device=self.dev)
    padB = pad.expand(T, -1)
    pkvB = DynamicCache(tuple((k.expand(T, -1, -1, -1).contiguous(), v.expand(T, -1, -1, -1).contiguous(), sw)
                              for k, v, sw in pkv))
    X = x0.expand(T, -1, -1).clone()
    nfe = K
    if INIT == "onestep":
        v0 = m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x0, timestep=ts[:1])
        a_hat = (x0 - v0)[0]
        X[:, :, :AREAL] = ts[:, None, None] * x0[:, :, :AREAL] + (1 - ts[:, None, None]) * a_hat[None, :, :AREAL]
        nfe += 1
    k_run, score = (K_EASY, None) if THR > 0 else (K, None)
    k = 0
    while k < k_run:
        V = m.denoise_step(prefix_pad_masks=padB, past_key_values=pkvB, x_t=X, timestep=ts)
        cum = x0 - DT * torch.cumsum(V, 0)
        Xn = torch.cat([x0, cum[:-1]], 0)
        k += 1
        if THR > 0 and k == K_EASY:
            score = float((Xn - X)[SCORE_STEP, :, :AREAL].float().pow(2).mean().sqrt())
            if score > THR:
                k_run = K
        X = Xn
    x = cum[-1:]
    nfe += k - K
    st.nfe = nfe
    st.extra = {"k": k, "score": round(score, 5) if score is not None else None}
    st.head = (self._t() - t0) * 1e3
    if not CHECKED:                                           # one-time check vs the sequential chunk (same x_0)
        CHECKED.append(1)
        seq, _ = self._euler(pad, pkv, x0, 0, T)
        err = float((x - seq)[0, :10, :AREAL].abs().mean())
        print(f"[picard] self-check: mean |a_picard - a_seq| (10 x 7) = {err:.4f}", flush=True)
    return x[:, :, : self.policy.config.output_features["action"].shape[0]], st


actioncache.CachedPI05Sampler.predict_chunk = predict_chunk
sys.argv[0] = os.path.join(HERE, "vlabench_eval.py")
runpy.run_path(sys.argv[0], run_name="__main__")
