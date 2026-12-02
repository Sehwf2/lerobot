"""lerobot-eval with step-wise fake-quantized pi0.5 action expert weights.

QSCHED env var, comma-separated "<kind>*<n>" summing to 10 steps, e.g. "bf16*10", "t4r*10", "t2r*4,t4r*6".
Kinds: bf16, int8, t4r/t3r/t2r (top bits of per-channel int8 + half-LSB), rtn4g (RTN int4, group 128).
"""

import atexit
import json
import os

import numpy as np
import torch

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.scripts import lerobot_eval

# Per-inference modes (batch size 1 only; weights are shared across a batch):
#   "adaptive:<low>:<high>:<W>"  high precision for this inference if the previous chunk shows a gripper
#                                toggle in its executed part or within the next W predicted steps
#   "random:<low>:<high>:<p>"    high precision with probability p (phase-blind control)
MODE = os.environ["QSCHED"].split(":")
if MODE[0] in ("adaptive", "random"):
    LOW, HIGH, PARAM = MODE[1], MODE[2], float(MODE[3])
    SCHED = [LOW] * 5 + [HIGH] * 5  # so setup() banks both kinds
else:
    MODE = None
    SCHED = [k for part in os.environ["QSCHED"].split(",") for k in [part.split("*")[0]] * int(part.split("*")[1])]
assert len(SCHED) == 10, SCHED
GRIP_Z0 = 0.0497  # normalized gripper value of a 0 command: (0 - mean) / std
EXEC = 10  # n_action_steps
stats = {"high": 0, "total": 0}
episode = {"prev": None}
rng = np.random.RandomState(0)
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def _asym(w, q):  # per output channel
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    s = ((hi - lo) / (2**q - 1)).clamp_min(1e-12)
    return torch.clamp(torch.round((w - lo) / s), 0, 2**q - 1) * s + lo


def _bcq_alt_z(w, q, iters=15, bias=True):  # rows of w; alternating BCQ (Xu et al. 2018), optional LUT-GEMM bias
    import itertools
    z = w.mean(-1, keepdim=True) if bias else torch.zeros_like(w[:, :1])
    r, B, A = w - z, [], []
    for _ in range(q):
        b = torch.where(r >= 0, 1.0, -1.0)
        a = r.abs().mean(-1, keepdim=True)
        B.append(b), A.append(a)
        r = r - a * b
    B = torch.stack(B, -1)
    combos = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=q)), device=w.device)
    for _ in range(iters):
        X = torch.cat([B, torch.ones_like(B[..., :1])], -1) if bias else B
        XtX = X.transpose(1, 2) @ X + 1e-6 * torch.eye(X.shape[-1], device=w.device)
        sol = torch.linalg.solve(XtX, X.transpose(1, 2) @ w[..., None])[..., 0]
        A, z = (sol[:, :q], sol[:, q:]) if bias else (sol, torch.zeros_like(w[:, :1]))
        idx = ((w - z)[..., None] - (combos @ A.T).T[:, None, :]).abs().argmin(-1)
        B = combos[idx]
    return (B * A[:, None, :]).sum(-1) + z


def quantize(w, kind):
    w = w.float()
    if kind == "bf16":
        return w
    if kind in ("asym2c", "asym3c"):
        return _asym(w, int(kind[4]))
    if kind == "bcqz2c":
        return _bcq_alt_z(w, 2)
    import re
    m = re.fullmatch(r"(asym|bcq)(\d)g(\d+)", kind)  # e.g. asym3g128, bcq2g256: group size along the input dim
    if m:
        out, inp = w.shape
        wg = w.reshape(-1, int(m.group(3)))
        q = int(m.group(2))
        r = _asym(wg, q) if m.group(1) == "asym" else _bcq_alt_z(wg, q, bias=False)
        return r.reshape(out, inp)
    m = re.fullmatch(r"sh(\d)to(\d)(c|g\d+)", kind)  # TASQ-style: n-bit floor storage, m-bit by right shift, mid dequant
    if m:
        from shift_offline import shift_q
        g = 0 if m.group(3) == "c" else int(m.group(3)[1:])
        return shift_q(w, int(m.group(1)), int(m.group(2)), "mid", g)
    m = re.fullmatch(r"prog(\d)(c|g\d+)", kind)  # nested BCQ: 2-plane alt + greedy planes 3-4, read first m planes
    if m:
        from nested_bcq import nested
        return nested(w, "prog", 0 if m.group(2) == "c" else int(m.group(2)[1:]))[int(m.group(1))]
    m = re.fullmatch(r"rbcq([\d.]+)_(\d)(c|g\d+)", kind)  # range-anchored BCQ, plane ratio r, read m planes
    if m:
        from rbcq import rbcq
        return rbcq(w, float(m.group(1)), 0 if m.group(3) == "c" else int(m.group(3)[1:]))[int(m.group(2))]
    if kind == "rtn4g":
        out, inp = w.shape
        wg = w.view(out, inp // 128, 128)
        sg = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7
        return (torch.clamp(torch.round(wg / sg), -8, 7) * sg).view(out, inp)
    s8 = w.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127
    q8 = torch.clamp(torch.round(w / s8), -128, 127)
    if kind == "int8":
        return q8 * s8
    drop = {"t4r": 4, "t3r": 5, "t2r": 6, "t1r": 7}[kind]  # low bits not read
    step = 2**drop
    return (torch.floor(q8 / step) * step + step // 2) * s8


state = {}


# Optional layer x step allocation: QALLOC=<json {"<group>|<depth block>|<stage>": bits}>, QALLOC_FMT=rbcq1.75 (per-channel).
# Groups q, kv, o, gate, up, down; depth blocks of 3 layers; stages "0-5", "6", "7", "8", "9"; missing cells = 4 bits.
QALLOC = os.environ.get("QALLOC")
GROUP_OF = {"q_proj": "q", "k_proj": "kv", "v_proj": "kv", "o_proj": "o", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
STAGE_STEPS = {"0-5": range(0, 6), "6": [6], "7": [7], "8": [8], "9": [9]}


def setup(model):
    named = [(n, m) for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules()
             if n.split(".")[-1] in TARGETS]
    linears = [m for _, m in named]
    if QALLOC:
        fmt = os.environ.get("QALLOC_FMT", "rbcq1.75")
        kinds = {b: f"{fmt}_{b}c" for b in (2, 3, 4)}
        bank = {k: [quantize(m.weight.data, k).to(m.weight.dtype) for m in linears] for k in kinds.values()}
        plan = [[kinds[4]] * len(linears) for _ in range(10)]
        for key, b in json.load(open(QALLOC)).items():
            g, blk, st = key.split("|")
            idx = [i for i, (n, _) in enumerate(named) if GROUP_OF[n.split(".")[-1]] == g and int(n.split(".")[0]) // 3 == int(blk)]
            for s in STAGE_STEPS[st]:
                for i in idx:
                    plan[s][i] = kinds[int(b)]
        state.update(linears=linears, bank=bank, current=[None] * len(linears), plan=plan)
        print(f"[eval_quant] layer x step allocation {QALLOC} ({fmt}), {len(linears)} expert linears")
        return
    bank = {k: [quantize(m.weight.data, k).to(m.weight.dtype) for m in linears] for k in set(SCHED)}
    state.update(linears=linears, bank=bank, current=None)
    print(f"[eval_quant] schedule {SCHED}, {len(linears)} expert linears")


def use_step(step):
    for i, (m, kind) in enumerate(zip(state["linears"], state["plan"][step])):
        if state["current"][i] != kind:
            m.weight.data.copy_(state["bank"][kind][i])
            state["current"][i] = kind


def use(kind):
    if state["current"] != kind:
        for m, w in zip(state["linears"], state["bank"][kind]):
            m.weight.data.copy_(w)
        state["current"] = kind


def euler_scheduled(denoise_fn, noise, num_steps, *, rtc_enabled=False, hard_prefix=None, **_):
    assert num_steps == 10 and not rtc_enabled and hard_prefix is None
    dt = -1.0 / num_steps
    x_t = noise
    for step in range(num_steps):
        use_step(step) if QALLOC else use(SCHED[step])
        t = torch.tensor(1.0 + step * dt, dtype=torch.float32, device=noise.device).expand(noise.shape[0])
        x_t = x_t + dt * denoise_fn(x_t, t)
    return x_t


orig_sample = mp.PI05Pytorch.sample_actions


def decide():
    if MODE[0] == "random":
        return HIGH if rng.rand() < PARAM else LOW
    prev = episode["prev"]
    if prev is None:
        return LOW
    g = np.sign(prev[: EXEC + int(PARAM)] - GRIP_Z0)
    return HIGH if (np.diff(g) != 0).any() else LOW


def sample_actions(self, *args, **kwargs):
    if not state:
        setup(self)
    if MODE is None:
        return orig_sample(self, *args, **kwargs)
    kind = decide()
    SCHED[:] = [kind] * 10
    out = orig_sample(self, *args, **kwargs)
    assert out.shape[0] == 1, "per-inference precision needs batch size 1"
    episode["prev"] = out[0, :, 6].float().cpu().numpy()
    stats["total"] += 1
    stats["high"] += kind == HIGH
    return out


orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    episode["prev"] = None
    return orig_reset(self, *a, **k)


@atexit.register
def dump():
    if MODE is not None and os.environ.get("QLOG"):
        stats["high_fraction"] = stats["high"] / max(stats["total"], 1)
        stats["avg_bits"] = {"t2r": 2, "t3r": 3, "t4r": 4}[LOW] * (1 - stats["high_fraction"]) + \
            {"t2r": 2, "t3r": 3, "t4r": 4}[HIGH] * stats["high_fraction"]
        json.dump(stats, open(os.environ["QLOG"], "w"), indent=1)


mp.PI05Pytorch.sample_actions = sample_actions
mp.PI05Policy.reset = reset
mp.euler_integrate = euler_scheduled

if __name__ == "__main__":
    lerobot_eval.main()
