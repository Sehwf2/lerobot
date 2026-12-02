"""Evaluation worker for the action-error search over BCQ alpha-selection rules (one per GPU).

Precomputes nested 2/3/4-bit per-channel BCQ banks for each rule in RULES (bcq_objectives.fit: Lp objective with
p in {2 (mse), 4, 6, 8, 12, 16}) plus r175 / r2, keeps them on the GPU, then serves jobs from
eval_logs/quant10/jobs/w<id>/: {"id", "cellrule": {"<group>|<block>": rule}, "default": rule, "bits": [10 widths],
"set": "cal" | "eval"} -> eval_logs/quant10/results/<id>.json with the action error vs bf16.
cal = tasks 3-5 x 2 seeds, eval = tasks 0-2 x 4 seeds. Groups q, kv, o, gate, up, down; blocks of 3 layers.
Usage: pworker.py <worker_id>
"""

import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import bcq_objectives as bo  # noqa: E402

WID = int(sys.argv[1])
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = list(range(6))"))

RULES = ["mse", "B_p4", "B_p6", "B_p8", "B_p12", "B_p16", "r175", "r2"]
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
GROUP_OF = {"q_proj": "q", "k_proj": "kv", "v_proj": "kv", "o_proj": "o", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
named = [(f"{GROUP_OF[n.split('.')[-1]]}|{int(n.split('.')[0]) // 3}", m)
         for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
orig = [m.weight.data.clone() for _, m in named]
bank = {}
t0 = time.time()
with torch.no_grad():
    for rule in RULES:
        recs = [bo.fit(w.float(), rule) for w in orig]
        for b in (2, 3, 4):
            bank[(rule, b)] = [r[b].to(w.dtype) for r, w in zip(recs, orig)]
        del recs
print(f"[w{WID}] banks ready in {time.time() - t0:.0f}s", flush=True)
cur = [None] * len(named)


def apply(choice):
    with torch.no_grad():
        for i, ch in enumerate(choice):
            if cur[i] != ch:
                named[i][1].weight.data.copy_(orig[i] if ch == "bf16" else bank[ch][i])
                cur[i] = ch


DT = -1.0 / STEPS
H, D = 10, 7


def tid(n):
    return int(n.split("[")[1].rstrip("]"))


def prep_of(obs, seeds):
    out = []
    for _, raw in obs:
        with torch.inference_mode():
            pad, pkv = prefix(pre(env_pre(dict(raw))))
        out.append((pad, pkv, [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in range(seeds)]))
    return out


SETS = {"cal": prep_of([o for o in observations if tid(o[0]) >= 3], 2),
        "eval": prep_of([o for o in observations if tid(o[0]) <= 2], 4)}


@torch.no_grad()
def finals(prep, plan):
    res = []
    with torch.inference_mode():
        for pad, pkv, noises in prep:
            for n in noises:
                x = n.clone()
                for s in range(STEPS):
                    apply(plan[s])
                    v, _ = expert_step(pad, pkv, x, 1.0 + s * DT, 0)
                    x = x + DT * v
                res.append(x[0, :H, :D])
    return torch.stack(res)


REF = {k: finals(p, [["bf16"] * len(named)] * STEPS) for k, p in SETS.items()}
jobs, results = Path(f"eval_logs/quant10/jobs/w{WID}"), Path("eval_logs/quant10/results")
jobs.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
(Path("eval_logs/quant10") / f"ready_w{WID}").write_text("1")
print(f"[w{WID}] ready", flush=True)
while True:
    pending = sorted(jobs.glob("*.json"))
    if not pending:
        if (Path("eval_logs/quant10") / "STOP").exists():
            break
        time.sleep(0.3)
        continue
    for jf in pending:
        try:
            job = json.loads(jf.read_text())
        except json.JSONDecodeError:
            continue
        rule_of = [job["cellrule"].get(cell, job["default"]) for cell, _ in named]
        plan = [[(r, job["bits"][s]) for r in rule_of] for s in range(STEPS)]
        e = (finals(SETS[job["set"]], plan) - REF[job["set"]]).abs().mean().item()
        tmp = results / f".{job['id']}.tmp"
        tmp.write_text(json.dumps({"id": job["id"], "err": e}))
        os.replace(tmp, results / f"{job['id']}.json")
        jf.unlink()
print(f"[w{WID}] stop", flush=True)
