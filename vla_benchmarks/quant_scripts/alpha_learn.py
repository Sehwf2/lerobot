"""Learn BCQ scale factors (alpha) by gradient descent on the final action error (bits b frozen, AlphaTuning-style).

Init: per-cell Lp rule from the action-error search (eval_logs/quant10/search.json) -> per row c, alpha_1..4 and
bit planes b (nested: m-bit weight = c + sum_{i<m} alpha_i b_i). Only alpha is trained, as alpha0 * exp(theta).
Loss: sum over widths m in {2,3,4} of lambda_m * mean |a_q - a_bf16| (first 10 actions x 7 dims) after the full
10-step denoising; the bf16 model is the teacher, so no labels are needed. The quantized weight of each width is
built once per trajectory and shared by all steps (gradients flow through every step back to alpha).
Train set: calibration observations (tasks 3-5 of the 4 suites) x seeds; held-out: evaluation observations (tasks 0-2).
Usage: alpha_learn.py <iters> <lr> [batch] [out_tag]
"""

import json
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent))
import bcq_objectives as bo  # noqa: E402

ITERS, LR = int(sys.argv[1]), float(sys.argv[2])
BATCH = int(sys.argv[3]) if len(sys.argv) > 3 else 4
TAG = sys.argv[4] if len(sys.argv) > 4 else "pilot"
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = list(range(6))"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUP_OF = {"q_proj": "q", "k_proj": "kv", "v_proj": "kv", "o_proj": "o", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
named = [(int(n.split(".")[0]), n.split(".")[-1], m)
         for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
for p in model.parameters():
    p.requires_grad_(False)
LAMBDA = {2: 0.5, 3: 0.3, 4: 0.2}
DT = -1.0 / STEPS
H_, D_ = 10, 7

# ---- init from the per-cell Lp search: c, alpha0, frozen bits
rule = json.load(open("eval_logs/quant10/search.json"))["cellrule"]
C, A0, BITS, THETA = [], [], [], []
with torch.no_grad():
    for L, kind, m in named:
        w = m.weight.data.float()
        _, c, a = bo.fit(w, rule[f"{GROUP_OF[kind]}|{L // 3}"], return_params=True)
        res, planes = w - c, []
        for i in range(4):
            b = torch.where(res >= 0, 1, -1).to(torch.int8)
            planes.append(b)
            res = res - a[:, i : i + 1] * b.float()
        C.append(c)
        A0.append(a)
        BITS.append(torch.stack(planes, -1))
        THETA.append(torch.zeros_like(a, requires_grad=True))
print(f"init done: {len(named)} linears, {sum(t.numel() for t in THETA)} trainable alphas", flush=True)


def weights(width):
    """Quantized bf16 weights for one width (differentiable in theta)."""
    out = []
    for c, a0, th, B in zip(C, A0, THETA, BITS):
        a = a0 * torch.exp(th)
        out.append((c + (B[..., :width].float() * a[:, None, :width]).sum(-1)).to(torch.bfloat16))
    return out


CUR = {"w": None}
orig_forward = {}
for i, (_, _, m) in enumerate(named):
    orig_forward[i] = m.forward

    def fwd(x, i=i, m=m):
        return F.linear(x, CUR["w"][i], m.bias) if CUR["w"] is not None else orig_forward[i](x)
    m.forward = fwd


def expert_step_grad(pad, cache, x, t):
    k = x.shape[1]
    cfg.chunk_size = k
    emb, spad, satt, adarms = model.embed_suffix(x, torch.full((1,), t, device=dev))
    plen = pad.shape[1]
    mask = torch.cat([pad[:, None, :].expand(1, k, plen), make_att_2d_masks(spad, satt)], dim=2)
    pos = pad.sum(-1)[:, None] + torch.cumsum(spad, dim=1) - 1
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
    c = clone_past_key_values(cache)
    out, _ = model.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(mask), position_ids=pos,
        past_key_values=c, inputs_embeds=[None, emb], use_cache=False, adarms_cond=[None, adarms],
    )
    return model.action_out_proj(out[1][:, -k:].float())


def traj(pad, pkv, noise, wlist, sched=None):
    """Final action chunk; wlist: per-width weight lists, sched: width per step (None = single width)."""
    x = noise.clone()
    for s in range(STEPS):
        CUR["w"] = wlist[sched[s]] if sched else wlist
        x = x + DT * expert_step_grad(pad, pkv, x, 1.0 + s * DT)
    CUR["w"] = None
    return x[0, :H_, :D_]


def tid(n):
    return int(n.split("[")[1].rstrip("]"))


def prep_of(obs, seeds, seed0):
    out = []
    for _, raw in obs:
        with torch.no_grad():
            pad, pkv = prefix(pre(env_pre(dict(raw))))
        for s in range(seeds):
            noise = torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(seed0 + s))
            with torch.no_grad():
                ref = traj(pad, pkv, noise, None)
            out.append((pad, pkv, noise, ref))
    return out


TRAIN = prep_of([o for o in observations if tid(o[0]) >= 3], 4, 100)
EVAL = prep_of([o for o in observations if tid(o[0]) <= 2], 4, 0)
print(f"train trajectories {len(TRAIN)}, eval trajectories {len(EVAL)}", flush=True)


@torch.no_grad()
def evaluate():
    W = {b: weights(b) for b in (2, 3, 4)}
    row = {}
    for name, sched in [("4bit", [4] * 10), ("3bit", [3] * 10), ("2bit", [2] * 10), ("2222222224", [2] * 9 + [4])]:
        row[name] = sum((traj(p, k, n, W, sched) - r).abs().mean().item() for p, k, n, r in EVAL) / len(EVAL)
    row["J"] = 0.5 * row["2bit"] + 0.3 * row["3bit"] + 0.2 * row["4bit"]
    return row


log = {"iters": ITERS, "lr": LR, "batch": BATCH, "curve": []}
e0 = evaluate()
log["eval_init"] = e0
print(f"[eval init ] 4b={e0['4bit']:.4f} 3b={e0['3bit']:.4f} 2b={e0['2bit']:.4f} sched2.2={e0['2222222224']:.4f} J={e0['J']:.4f}", flush=True)
opt = torch.optim.Adam(THETA, lr=LR)
rng = random.Random(0)
t0 = time.time()
for it in range(1, ITERS + 1):
    opt.zero_grad()
    tot = 0.0
    for p, k, n, r in rng.sample(TRAIN, BATCH):
        for b, lam in LAMBDA.items():
            loss = lam * (traj(p, k, n, weights(b)) - r).abs().mean() / BATCH
            loss.backward()
            tot += loss.item()
    opt.step()
    if it % 10 == 0 or it == 1:
        drift = max(t.abs().max().item() for t in THETA)
        log["curve"].append({"it": it, "train_loss": tot, "max_log_alpha_change": drift})
        print(f"it {it:4d} train_loss={tot:.4f} max|log alpha change|={drift:.3f} ({time.time() - t0:.0f}s)", flush=True)
    if it % 50 == 0 or it == ITERS:
        e = evaluate()
        log["curve"][-1]["eval"] = e
        print(f"[eval it {it:4d}] 4b={e['4bit']:.4f} 3b={e['3bit']:.4f} 2b={e['2bit']:.4f} sched2.2={e['2222222224']:.4f} J={e['J']:.4f}", flush=True)
        json.dump(log, open(f"eval_logs/quant12/alpha_{TAG}.json", "w"), indent=1)
torch.save({"theta": [t.detach().cpu() for t in THETA]}, f"eval_logs/quant12/alpha_{TAG}_theta.pt")
print("saved", flush=True)
