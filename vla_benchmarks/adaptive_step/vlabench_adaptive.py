"""VLABench driver for risk-aware adaptive step count (adaptive_flow.py) on the pi0.5 VLABench model.

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base); at runtime it
  * wraps the preprocessor to see the raw observation (state (pos - robot_frame, euler, gripper), camera images),
  * replaces CachedPI05Sampler.predict_chunk.
Modes (--as_mode, stripped from argv before vlabench_eval parses it):
  shadow  robot runs the native 10-step chunk (identical to the base run: same global-RNG noise draw); for the same
          x_0 it also computes the probe (v0, v1, c, kappa) and both branch results (coarse 2-NFE, fine 2+7-NFE) and
          logs task signals + chunks for fit_risk.py.
  closed  robot runs the adaptive chunk with the parameters of --as_params (json from fit_risk.py);
          --as_force {coarse,fine,native} forces one branch for ablations (fixed 2-NFE etc.).
Per-inference log <out>/adaptive_<mode>.npz (signals, R, c, kappa, branch, nfe, chunks in shadow mode); per-episode
results in <out>/test_base_nfe10_noise<seed>.jsonl as usual (its "nfe" field = this inference's NFE).
usage (VLABench venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/adaptive_step/vlabench_adaptive.py --as_mode shadow \
      --phase test --mode base --nfe 10 --replan 5 --episodes 5 --noise_seed 0 --out eval_logs/vlabench/adaptive/shadow
--replan 5 (the model's n_action_steps; chunk_size is 10) leaves a 5-action overlap for s2 / s4.
"""

import atexit
import json
import os
import runpy
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
AC = os.path.join(os.path.dirname(HERE), "actioncache")
sys.path.insert(0, HERE)
sys.path.insert(0, AC)
import actioncache  # noqa: E402
from adaptive_flow import SIGNALS, AdaptiveConfig, AdaptiveFlow, VLABenchSignals, task_risk  # noqa: E402

import lerobot.policies as lp  # noqa: E402


def _pop(name, default, cast=str):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


MODE = _pop("--as_mode", "shadow")
PARAMS = _pop("--as_params", None)
FORCE = _pop("--as_force", None)
assert MODE in ("shadow", "closed") and FORCE in (None, "coarse", "fine", "native")
CFG = AdaptiveConfig.from_dict(json.load(open(PARAMS))) if PARAMS else AdaptiveConfig()
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), ".")

RAW = {}
REPLAN = int(next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--replan"), 10))
SIG = VLABenchSignals(replan=REPLAN)
print(f"[adaptive] mode={MODE} force={FORCE} replan={REPLAN} params={PARAMS} cfg={CFG.to_dict()}", flush=True)
LOG = {k: [] for k in ("ep", "idx", "R", "c", "kappa", "branch", "nfe", "first", *SIGNALS)}
CH = {k: [] for k in ("n_base", "n_coarse", "n_fine", "p_base", "p_coarse", "p_fine")}
EP = {"episode": -1}

_orig_make = lp.make_pre_post_processors


def make_pre_post_processors(*a, **k):
    pre, post = _orig_make(*a, **k)

    def pre_wrapped(batch):
        RAW["state"] = batch["observation.state"][0].cpu().numpy().copy()
        RAW["imgs"] = [batch[k][0].float().mean(0).cpu().numpy() for k in sorted(batch)
                       if k.startswith("observation.images.")]                    # grayscale [0,1] per camera
        return pre(batch)
    return pre_wrapped, post


lp.make_pre_post_processors = make_pre_post_processors


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None
    g = sys.modules["__main__"].__dict__
    agent, post = g["agent"], g["post"]
    if len(agent.log) == 0:
        EP["episode"] += 1
        SIG.reset()
    SIG.observe(RAW["state"], RAW["imgs"])
    s = SIG.compute()
    first = SIG.first
    m = self.model
    shape = (1, self.H, self.mcfg.max_action_dim)
    x0 = m.sample_noise(shape, self.dev)                       # same global-RNG draw as the base run
    nA = self.policy.config.output_features["action"].shape[0]
    R = None if first else task_risk(s, CFG.risk)
    st = actioncache.StepTimes()
    if MODE == "shadow":
        out, st = actioncache.CachedPI05Sampler._orig_predict(self, batch, noise=x0)   # native 10 steps
        pad, pkv, _ = self._prefix(batch, actioncache.StepTimes())
        flow = AdaptiveFlow(lambda x, t: m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=t))
        v0, xp, v1 = flow.probe(x0, CFG)
        from adaptive_flow import curvature, straightness
        c, kappa = straightness(v0, v1, CFG.real_dims), curvature(v0, v1, CFG.real_dims)
        xc = xp - CFG.probe_t * v1
        xf = flow.fine_from_probe(xp, v1, CFG)
        for name, x in (("base", out), ("coarse", xc[:, :, :nA]), ("fine", xf[:, :, :nA])):
            CH[f"n_{name}"].append(x[0].float().cpu().numpy())
            CH[f"p_{name}"].append(post(x)[0].float().cpu().numpy())
        info = {"branch": "shadow", "nfe": 10, "c": c, "kappa": kappa}
        result = out
    else:
        pad, pkv, _ = self._prefix(batch, st)
        flow = AdaptiveFlow(lambda x, t: m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=t))
        t0 = self._t()
        if FORCE == "native":
            x, info = flow.native(x0, CFG.native_steps), {"branch": "native", "nfe": CFG.native_steps}
        elif FORCE in ("coarse", "fine"):
            v0, xp, v1 = flow.probe(x0, CFG)
            x = xp - CFG.probe_t * v1 if FORCE == "coarse" else flow.fine_from_probe(xp, v1, CFG)
            info = {"branch": FORCE, "nfe": 2 if FORCE == "coarse" else 1 + CFG.fine_steps}
        else:
            x, info = flow.run(x0, R, CFG, first=first)
        st.head = (self._t() - t0) * 1e3
        st.nfe = info["nfe"]
        result = x[:, :, :nA]
    SIG.commit(result[0].float().cpu().numpy(), post(result)[0].float().cpu().numpy())
    LOG["ep"].append(EP["episode"]); LOG["idx"].append(len(agent.log)); LOG["first"].append(first)
    LOG["R"].append(np.nan if R is None else R); LOG["branch"].append(info["branch"]); LOG["nfe"].append(info["nfe"])
    LOG["c"].append(info.get("c", np.nan)); LOG["kappa"].append(info.get("kappa", np.nan))
    for k in SIGNALS:
        LOG[k].append(s[k])
    return result, st


actioncache.CachedPI05Sampler._orig_predict = actioncache.CachedPI05Sampler.predict_chunk
actioncache.CachedPI05Sampler.predict_chunk = predict_chunk


@atexit.register
def _dump():
    if LOG["ep"]:
        arr = {k: np.array(v) for k, v in LOG.items()}
        arr.update({k: np.stack(v) for k, v in CH.items() if v})
        np.savez(os.path.join(OUT, f"adaptive_{MODE}.npz"), cfg=json.dumps(CFG.to_dict()), force=str(FORCE), **arr)
        nfe = arr["nfe"]
        print(f"[adaptive] saved {len(nfe)} inferences, mean NFE {nfe.mean():.2f}, branches "
              f"{dict(zip(*np.unique(arr['branch'], return_counts=True)))}", flush=True)


sys.argv[0] = os.path.join(AC, "vlabench_eval.py")
runpy.run_path(sys.argv[0], run_name="__main__")
