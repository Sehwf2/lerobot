"""Per-denoising-step sensitivity of nested weight precision (stage 1 of the step-schedule study).

Flow matching / Euler (dt = -0.1): delta_{k+1} = (I + dt J_k) delta_k + dt theta_k, final delta_N = sum_k C_k theta_k.
With J ~ 0 (TASQ App. D style) C_k = dt for all k, so step sensitivity must be measured:
  1-a  step k at low bits (2/3), all other steps bf16 (also: other steps at 4 bits)  -> action error per k
  1-b  theta_k = v_q(x_k) - v_bf16(x_k) on the bf16 reference trajectory            -> local error size per k
  1-c  gain G_k = |final deviation| / |dt * theta_k| (actual error direction) and for random directions
  1-d  linearity: |sum_k delta_N^(k)| vs delta_N(all steps low) (vector sum of single-step deviations)
  layers part: layer group (qkv / o / gate_up / down) x step at 2 bits, others bf16.
Usage: step_sens.py <fmt> <part>  fmt in {rbcq175c, r2c, r2g256}, part in {main, layers}.
Action error = mean |a - a_bf16| over first 10 actions x 7 dims, 12 LIBERO observations x 4 noise seeds.
"""

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from rbcq import rbcq  # noqa: E402

FMT, PART = sys.argv[1], sys.argv[2]
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = [0, 1, 2]"))

R_, G_ = {"rbcq175c": (1.75, 0), "r2c": (2.0, 0), "r2g256": (2.0, 256)}[FMT]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUPS = {"qkv": ("q_proj", "k_proj", "v_proj"), "o": ("o_proj",), "gate_up": ("gate_proj", "up_proj"), "down": ("down_proj",)}
named = [(n, m) for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
bank = {"bf16": [m.weight.data.clone() for _, m in named]}
with torch.no_grad():
    rec = [rbcq(m.weight.data.float(), R_, G_) for _, m in named]
    for b in (2, 3, 4):
        bank[b] = [r[b].to(m.weight.dtype) for r, (_, m) in zip(rec, named)]
del rec
cur = {"key": None}


def set_weights(kind, group=None):
    """kind: 'bf16' or bits; group: restrict low-bit to one layer group (others bf16)."""
    key = (kind, group)
    if cur["key"] == key:
        return
    with torch.no_grad():
        for i, (n, m) in enumerate(named):
            use = kind if (group is None or n.split(".")[-1] in GROUPS[group]) else "bf16"
            m.weight.data.copy_(bank[use][i])
    cur["key"] = key


DT = -1.0 / STEPS
SEEDS, H, D = 4, 10, 7
prep = []
for _, raw in observations:
    with torch.inference_mode():
        pad, pkv = prefix(pre(env_pre(dict(raw))))
    noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(SEEDS)]
    prep.append((pad, pkv, noises))


@torch.no_grad()
def traj(pad, pkv, noise, sched):
    """sched: list of (kind, group) per step. Returns final x."""
    x = noise.clone()
    for s in range(STEPS):
        set_weights(*sched[s])
        v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
        x = x + DT * v
    return x


BF = [("bf16", None)] * STEPS
with torch.inference_mode():
    refs = [[traj(pad, pkv, n, BF) for n in noises] for pad, pkv, noises in prep]


def deviations(sched):
    with torch.inference_mode():
        return [traj(pad, pkv, n, sched)[0, :H, :D] - r[0, :H, :D]
                for (pad, pkv, noises), rr in zip(prep, refs) for n, r in zip(noises, rr)]


def err(devs):
    return sum(d.abs().mean().item() for d in devs) / len(devs)


out = {"fmt": FMT, "r": R_, "g": G_}
if PART == "main":
    for b in (2, 3):
        res = {}
        # all steps low
        all_low = deviations([(b, None)] * STEPS)
        res["all_steps"] = err(all_low)
        res["all_4bit"] = err(deviations([(4, None)] * STEPS))
        single, single_on4, devsum = [], [], None
        for k in range(STEPS):
            sch = list(BF)
            sch[k] = (b, None)
            dk = deviations(sch)
            single.append(err(dk))
            devsum = dk if devsum is None else [a + c for a, c in zip(devsum, dk)]
            sch4 = [(4, None)] * STEPS
            sch4[k] = (b, None)
            single_on4.append(err(deviations(sch4)))
            print(f"[{FMT}] {b}bit at step {k} only: err={single[-1]:.4f} (others 4bit: {single_on4[-1]:.4f})", flush=True)
        res["single_step_err"] = single
        res["single_step_err_others4bit"] = single_on4
        res["sum_of_single_vectors_err"] = err(devsum)
        res["sum_of_single_norms"] = sum(single)
        # 1-b / 1-c: theta_k on the bf16 trajectory, its propagated gain, and random-direction gain
        theta, gain, gain_rand = [0.0] * STEPS, [0.0] * STEPS, [0.0] * STEPS
        with torch.inference_mode():
            for (pad, pkv, noises), rr in zip(prep, refs):
                for n, r in zip(noises, rr):
                    x = n.clone()
                    for s in range(STEPS):
                        t = 1.0 + s * DT
                        set_weights("bf16")
                        v_ref, _ = expert_step(pad, pkv, x, t, 0)
                        set_weights(b)
                        v_q, _ = expert_step(pad, pkv, x, t, 0)
                        inj = DT * (v_q - v_ref)
                        theta[s] += inj[0, :, :D].abs().mean().item() / abs(DT)
                        # propagate the injected error through bf16 steps s+1..N-1 from x_{s+1}
                        def tail(x0):
                            xx = x0
                            set_weights("bf16")
                            for j in range(s + 1, STEPS):
                                vv, _ = expert_step(pad, pkv, xx, 1.0 + j * DT, 0)
                                xx = xx + DT * vv
                            return xx
                        x_next = x + DT * v_ref
                        base = tail(x_next)
                        g1 = (tail(x_next + inj) - base)[0, :H, :D].norm() / inj[0, :, :D].norm().clamp_min(1e-12)
                        u = torch.randn_like(inj)
                        u = u * inj.norm() / u.norm()
                        g2 = (tail(x_next + u) - base)[0, :H, :D].norm() / u[0, :, :D].norm().clamp_min(1e-12)
                        gain[s] += g1.item()
                        gain_rand[s] += g2.item()
                        x = x_next
        nobs = len(prep) * SEEDS
        res["theta_mean_abs"] = [v / nobs for v in theta]
        res["gain_actual_dir"] = [v / nobs for v in gain]
        res["gain_random_dir"] = [v / nobs for v in gain_rand]
        out[f"{b}bit"] = res
        print(f"[{FMT}] {b}bit summary: all-steps={res['all_steps']:.4f}  |sum of single-step vectors|={res['sum_of_single_vectors_err']:.4f}  "
              f"sum of single errs={res['sum_of_single_norms']:.4f}", flush=True)
        print(f"[{FMT}] {b}bit theta_k: " + " ".join(f"{v:.4f}" for v in res["theta_mean_abs"]), flush=True)
        print(f"[{FMT}] {b}bit gain (actual dir): " + " ".join(f"{v:.2f}" for v in res["gain_actual_dir"]), flush=True)
        print(f"[{FMT}] {b}bit gain (random dir): " + " ".join(f"{v:.2f}" for v in res["gain_random_dir"]), flush=True)
        json.dump(out, open(f"eval_logs/quant5/step_sens_{FMT}_{PART}.json", "w"), indent=1)
else:
    res = {}
    for gname in GROUPS:
        row = []
        for k in range(STEPS):
            sch = list(BF)
            sch[k] = (2, gname)
            row.append(err(deviations(sch)))
        res[gname] = row
        sch_all = [(2, gname)] * STEPS
        res[gname + "_all_steps"] = err(deviations(sch_all))
        print(f"[{FMT}] 2bit {gname:7s} per step: " + " ".join(f"{v:.4f}" for v in row) + f" | all steps {res[gname + '_all_steps']:.4f}", flush=True)
        out["layers_2bit"] = res
        json.dump(out, open(f"eval_logs/quant5/step_sens_{FMT}_{PART}.json", "w"), indent=1)
set_weights("bf16")
print("saved", flush=True)
