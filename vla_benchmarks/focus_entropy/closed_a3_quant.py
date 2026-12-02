"""RoboCasa closed loop: A3-VLA Jump & Refine 2-step integration with step-wise fake-quantized action-expert weights.

A3 (t = 0 noise convention) jumps 0 -> 0.9 then refines 0.9 -> 1. In lerobot's convention (t = 1 noise, t = 0 actions)
that is the time list [1.0, 0.1, 0.0]: step 0 = Jump (dt = -0.9, from pure noise), step 1 = Refine (dt = -0.1).
Single noise candidate (= A3 ablation row "no component", 47.31% in the paper), 50 actions executed per chunk, state /
action reorder as collect_robocasa.py --reorder.
--qsched "<jump spec>,<refine spec>": each spec is bf16 or any fp_formats.py spec applied to the 126 expert linears
(q/k/v/o/gate/up/down x 18), e.g. rbcq1.75_c+keep1 (4-bit, top-1% |w| exact), rbcq1.75_c@2+keep1 (nested 2-bit planes).
--times overrides the time list (default 1,0.1,0) and then needs one spec per step.
The noise RNG is reseeded at every episode start from (--noise_seed, episode counter), so arms with the same task split
see the same scenes and the same initial noise per episode.
usage (RoboCasa venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/closed_a3_quant.py --qsched "rbcq1.75_c@2+keep1,rbcq1.75_c+keep1" \
    --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
    --env.type=robocasa --env.task=<tasks> "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 \
    --eval.n_episodes=10 --eval.use_async_envs=false --seed=4000 --output_dir=<dir>
"""

import atexit
import os
import sys

import torch

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.scripts import lerobot_eval

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "quant_scripts"))
from fp_formats import quantize as fp_quantize  # noqa: E402


def _pop(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


TIMES = [float(x) for x in _pop("--times", "1,0.1,0").split(",")]
SCHED = _pop("--qsched", "bf16,bf16").split(",")
NOISE_SEED = int(_pop("--noise_seed", "0"))
COMPARE = "--compare" in sys.argv and not sys.argv.remove("--compare")   # shadow 10-step bf16 chunk from the same noise
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
CMP = {"sched": [], "ref": []}
assert len(SCHED) == len(TIMES) - 1, (SCHED, TIMES)
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
ST = {"policy": None, "bank": None, "linears": None, "current": None, "episode": -1, "inferences": 0}
print(f"[a3q] times {TIMES} qsched {SCHED} noise_seed {NOISE_SEED}", flush=True)


def setup(policy):
    lin = [m for n, m in policy.model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
           if n.split(".")[-1] in TARGETS]
    bank = {}
    for k in sorted(set(SCHED) | ({"bf16"} if COMPARE else set())):
        bank[k] = [m.weight.data.clone() if k == "bf16" else fp_quantize(m.weight.data.float(), k).to(m.weight.dtype)
                   for m in lin]
        err = sum((b.float() - m.weight.data.float()).norm() ** 2 for b, m in zip(bank[k], lin)) ** 0.5
        ref = sum(m.weight.data.float().norm() ** 2 for m in lin) ** 0.5
        print(f"[a3q] {k}: relative weight error {float(err / ref):.4f}", flush=True)
    ST.update(linears=lin, bank=bank)
    print(f"[a3q] {len(lin)} expert linears", flush=True)


def use(kind):
    if ST["linears"] is None:
        return
    if ST["current"] != kind:
        for m, w in zip(ST["linears"], ST["bank"][kind]):
            m.weight.data.copy_(w)
        ST["current"] = kind


class _Pre:
    def __init__(self, pre):
        self._pre = pre

    def __call__(self, obs):
        return self._pre({**obs, "observation.state": obs["observation.state"][..., S_E2M]})

    def __getattr__(self, n):
        return getattr(self._pre, n)


class _Post:
    def __init__(self, post):
        self._post = post

    def __call__(self, a):
        return self._post(a)[..., A_M2E]

    def __getattr__(self, n):
        return getattr(self._post, n)


_orig_make = lerobot_eval.make_pre_post_processors
lerobot_eval.make_pre_post_processors = lambda *a, **k: (lambda pp: (_Pre(pp[0]), _Post(pp[1])))(_orig_make(*a, **k))


def euler_schedule(denoise_fn, noise, num_steps, **kw):   # num_steps (checkpoint default 10) is ignored
    ST["inferences"] += 1
    if ST["bank"] is None and "bank" not in NO:   # first inference: checkpoint weights are loaded by now
        setup(ST["policy"])
    x = noise
    for i, (t, tn) in enumerate(zip(TIMES[:-1], TIMES[1:])):
        use(SCHED[i])
        tt = torch.tensor(t, dtype=torch.float32, device=noise.device).expand(noise.shape[0])
        x = x + (tn - t) * denoise_fn(x, tt)
    if COMPARE:                                   # shadow reference; does not touch the rollout or the RNG
        use("bf16")
        y = noise
        for i in range(10):
            tt = torch.full((noise.shape[0],), 1.0 - i / 10, dtype=torch.float32, device=noise.device)
            y = y - 0.1 * denoise_fn(y, tt)
        CMP["sched"].append(x[0].float().cpu().numpy()); CMP["ref"].append(y[0].float().cpu().numpy())
    return x


NO = set(os.environ.get("A3Q_DISABLE", "").split(","))   # debug: any of euler,seed,bank
print(f"[a3q] disabled: {sorted(NO - {''})}", flush=True)
if "euler" not in NO:
    mp.euler_integrate = euler_schedule
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    ST["policy"] = self          # NOTE: PI05Policy.__init__ calls reset() BEFORE the checkpoint is loaded, so the
    ST["episode"] += 1             # weight bank must not be built here (it would hold random-init weights)
    if "seed" not in NO:
        torch.manual_seed((NOISE_SEED * 1_000_003 + ST["episode"] * 7919) % 2**31)
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset
def _dump_cmp():
    if COMPARE and CMP["sched"]:
        import numpy as np
        np.savez_compressed(os.path.join(OUTDIR, "a3q_compare.npz"), sched=np.stack(CMP["sched"]), ref=np.stack(CMP["ref"]))
        print(f"[a3q] saved {len(CMP['sched'])} compare chunks", flush=True)


atexit.register(_dump_cmp)
atexit.register(lambda: print(f"[a3q] {ST['inferences']} inferences over {ST['episode']} episodes", flush=True))

if __name__ == "__main__":
    lerobot_eval.main()
