"""VLABench closed loop with step-wise fake-quantized pi0.5 action-expert weights.

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base --nfe 10); at runtime it
  * swaps the expert linear weights before every denoising step according to --qsched,
  * reseeds the noise RNG at the start of every episode from (noise_seed, task, episode), so every schedule sees
    the same scene AND the same noise stream per episode, independent of task sharding / episode order.
    (This differs from the plain base runs, whose noise depends on the order of all earlier inferences, so the
    bf16 reference must be run with this script too.)

--qsched: comma-separated "<kind>*<n>" summing to 10 steps; step 0 is t=1 (pure noise), step 9 is the last one.
  kinds: bf16 | rbcq<r>_<bits>c (per channel) | rbcq<r>_<bits>g<group>   e.g. rbcq1.75_2c
         | any fp_formats.py spec, e.g. nvfp4, mxfp4, fp4_c, nf4_g64, rbcq1.75_c+keep1
  e.g. "bf16*10", "rbcq1.75_4c*10", "rbcq1.75_2c*9,rbcq1.75_4c*1" (late-high), "rbcq1.75_4c*1,rbcq1.75_2c*9"
Weight-only, data-free, same 7 linear types per expert layer as quant_scripts/eval_quant.py.

usage (VLABench venv, idle GPU, cwd = lerobot/):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/quant_scripts/vlabench_quant.py --qsched "rbcq1.75_2c*9,rbcq1.75_4c*1" \
      --phase test --mode base --nfe 10 --noise_seed 0 --out eval_logs/vlabench/quant/late22
"""

import os
import re
import runpy
import sys
import zlib

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
AC = os.path.join(os.path.dirname(HERE), "actioncache")
sys.path.insert(0, HERE)
sys.path.insert(0, AC)
import actioncache  # noqa: E402
from fp_formats import quantize as fp_quantize  # noqa: E402
from rbcq import rbcq  # noqa: E402

i = sys.argv.index("--qsched")
QSCHED = sys.argv[i + 1]
del sys.argv[i:i + 2]
SCHED = [k for part in QSCHED.split(",") for k in [part.split("*")[0]] * int(part.split("*")[1])]
assert len(SCHED) == 10, SCHED
NOISE_SEED = int(next((sys.argv[j + 1] for j, a in enumerate(sys.argv) if a == "--noise_seed"), 0))
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
state = {}


def quantize(w, kind):
    w = w.float()
    if kind == "bf16":
        return w
    m = re.fullmatch(r"rbcq([\d.]+)_(\d)(c|g\d+)", kind)
    if m:
        return rbcq(w, float(m.group(1)), 0 if m.group(3) == "c" else int(m.group(3)[1:]))[int(m.group(2))]
    return fp_quantize(w, kind)                       # fp_formats.py specs: nvfp4, mxfp4, fp4_c, rbcq1.75_c+keep1, ...


def setup(model):
    linears = [m for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
               if n.split(".")[-1] in TARGETS]
    bank = {}
    for k in sorted(set(SCHED)):
        bank[k] = [quantize(m.weight.data, k).to(m.weight.dtype) for m in linears]
        err = sum((b.float() - m.weight.data.float()).norm() ** 2 for b, m in zip(bank[k], linears)) ** 0.5
        ref = sum(m.weight.data.float().norm() ** 2 for m in linears) ** 0.5
        print(f"[vlabench_quant] {k}: relative weight error {float(err / ref):.4f}", flush=True)
    state.update(linears=linears, bank=bank, current=None)
    print(f"[vlabench_quant] schedule {SCHED}, {len(linears)} expert linears, noise_seed {NOISE_SEED}", flush=True)


def use(kind):
    if state["current"] != kind:
        for m, w in zip(state["linears"], state["bank"][kind]):
            m.weight.data.copy_(w)
        state["current"] = kind


@torch.no_grad()
def _euler(self, pad, pkv, x, t_start_step, n_steps, record_after=None):
    assert self.N == 10 and t_start_step == 0 and n_steps == 10 and record_after is None
    dt = -1.0 / self.N
    for step in range(n_steps):
        use(SCHED[step])
        tt = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=self.dev).expand(x.shape[0])
        x = x + dt * self.model.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=tt)
    return x, None


_orig_predict = actioncache.CachedPI05Sampler.predict_chunk


def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None
    if not state:
        setup(self.model)
    g = sys.modules["__main__"].__dict__
    if len(g["agent"].log) == 0:                     # first inference of an episode
        rec = g["rec"]
        torch.manual_seed((NOISE_SEED * 1_000_003 + rec["seed"] * 101 + zlib.crc32(rec["task"].encode())) % 2**31)
    return _orig_predict(self, batch)


actioncache.CachedPI05Sampler._euler = _euler
actioncache.CachedPI05Sampler.predict_chunk = predict_chunk

sys.argv[0] = os.path.join(AC, "vlabench_eval.py")
runpy.run_path(sys.argv[0], run_name="__main__")
