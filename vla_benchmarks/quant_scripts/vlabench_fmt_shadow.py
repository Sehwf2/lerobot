"""Shadow measurement on VLABench: action error of 4-bit weight formats (integer / BCQ / FP4 / NF4) of the pi0.5
action expert, vs the bf16 chunk, with the SAME noise.

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base --nfe 10); the robot is driven
by the normal bf16 chunk. At every inference the chunk is recomputed with the expert's 7 linear types (q k v o gate up
down, all 18 layers, all 10 denoising steps) replaced by each fake-quantized bank (fp_formats.quantize), plus a bf16
chunk from a second noise (natural sampling variability = yardstick).
Per variant and inference: err (mean |a - a_bf16| over the H x 7 executed dims, normalized space), err_pos / err_rot /
err_grip, flip (share of actions whose gripper command differs). Anchors with closed-loop results on this benchmark
(noise seed 0, 200 eps): rbcq1.75_c = all4 24.0%, rbcq1.75_c@2 = all2 9.7%, bf16 35.8%.
Output <out>/fmt_shadow.npz (rewritten every 25 inferences).
usage (VLABench venv, idle GPU, cwd = lerobot/):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/quant_scripts/vlabench_fmt_shadow.py --phase test --mode base --nfe 10 --episodes 3 \
      --noise_seed 0 --tasks select_poker --out eval_logs/vlabench/fmt_shadow/t0
"""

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
from fp_formats import quantize  # noqa: E402

SPECS = ["int4_c", "rbcq1.75_c", "rbcq1.75_c+keep1", "fp4_c", "fp4_c+keep1", "nf4_c",
         "int4_g64", "nf4_g64", "int4_g32", "fp4_g32", "mxfp4", "int4_g16", "nvfp4",
         "rbcq1.75_c@3", "rbcq1.75_c@2"]
VARIANTS = SPECS + ["noiseB"]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), ".")
S = {"rows": [], "episode": -1, "checked": False}


def setup(model):
    lin = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
           if n.split(".")[-1] in TARGETS]
    bank = {"bf16": [m.weight.data.clone() for m in lin]}
    ref = sum(float(w.float().norm() ** 2) for w in bank["bf16"]) ** 0.5
    for sp in SPECS:
        bank[sp] = [quantize(w, sp).to(w.dtype) for w in bank["bf16"]]
        err = sum(float((q.float() - w.float()).norm() ** 2) for q, w in zip(bank[sp], bank["bf16"])) ** 0.5
        print(f"[fmt] {sp:18s} relative weight error {err / ref:.4f}", flush=True)
    S.update(lin=lin, bank=bank, cur="bf16")
    print(f"[fmt] {len(lin)} expert linears, {len(SPECS)} formats, "
          f"GPU memory {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)


def use(sp):
    if S["cur"] != sp:
        for m, w in zip(S["lin"], S["bank"][sp]):
            m.weight.data.copy_(w)
        S["cur"] = sp


def _err(g, c, ref):
    post = g["post"]
    d = (c[0].float() - ref[0].float()).abs()[:, :7]
    gc = post(c.clone())[0, :, 6].float() >= 0.1
    gr = post(ref.clone())[0, :, 6].float() >= 0.1
    return float(d.mean()), float(d[:, :3].mean()), float(d[:, 3:6].mean()), float(d[:, 6].mean()), \
        float((gc != gr).float().mean())


_orig_predict = actioncache.CachedPI05Sampler.predict_chunk


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None, "shadow mode wraps the base sampler only"
    g = sys.modules["__main__"].__dict__
    if "lin" not in S:
        setup(self.model)
    if len(g["agent"].log) == 0:
        S["episode"] += 1
    shape = (1, self.H, self.mcfg.max_action_dim)
    x0 = self.model.sample_noise(shape, self.dev)                        # same RNG draw as the unwrapped base path
    use("bf16")
    out, st = _orig_predict(self, batch, noise=x0)                       # full-precision chunk, controls the robot
    if not S["checked"]:                                                 # swapping back to bf16 must be exact
        use(SPECS[-1])
        e2 = _err(g, _orig_predict(self, batch, noise=x0)[0], out)[0]
        use("bf16")
        e0 = _err(g, _orig_predict(self, batch, noise=x0)[0], out)[0]
        print(f"[fmt] sanity: bf16 after swap err {e0:.2e} (must be 0), {SPECS[-1]} err {e2:.4f} (must be > 0); "
              f"H={self.H}", flush=True)
        assert e0 < 1e-6 < e2
        S["checked"] = True
    errs = []
    for sp in SPECS:
        use(sp)
        errs.append(_err(g, _orig_predict(self, batch, noise=x0)[0], out))
    use("bf16")
    gen = torch.Generator().manual_seed(len(S["rows"]) * 7919 + S["episode"])
    xB = torch.randn(shape, generator=gen).to(device=x0.device, dtype=x0.dtype)
    errs.append(_err(g, _orig_predict(self, batch, noise=xB)[0], out))
    S["rows"].append({"episode": S["episode"], "task": g["rec"]["task"], "ep_i": g["rec"]["episode"],
                      "idx": len(g["agent"].log), "err": np.array(errs, np.float32)})
    if len(S["rows"]) % 25 == 0:
        dump()
        e = np.stack([r["err"] for r in S["rows"]])[:, :, 0].mean(0)
        print(f"[fmt] {len(S['rows'])} inferences, mean err " + " ".join(f"{n}:{v:.4f}" for n, v in zip(VARIANTS, e)),
              flush=True)
    return out, st


def dump():
    R = S["rows"]
    if R:
        np.savez(os.path.join(OUT, "fmt_shadow.npz"), variants=np.array(VARIANTS),
                 err=np.stack([r["err"] for r in R]), episode=np.array([r["episode"] for r in R]),
                 task=np.array([r["task"] for r in R]), ep_i=np.array([r["ep_i"] for r in R]),
                 idx=np.array([r["idx"] for r in R]))


actioncache.CachedPI05Sampler.predict_chunk = predict_chunk
sys.argv[0] = os.path.join(AC, "vlabench_eval.py")
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
finally:
    dump()
    print(f"[fmt] saved {len(S['rows'])} inferences", flush=True)
