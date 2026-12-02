"""Persistent evaluation worker for the measured layer x step allocation search (one per GPU).

Loads the model and the rbcq175c 2/3/4-bit banks once, then polls eval_logs/quant7/jobs/w<id>/ for job files
{"id", "alloc": {"<group>|<block>|<stage>": bits}, "set": "cal" | "eval"} and writes eval_logs/quant7/results/<id>.json
with the action error vs bf16. cal = calibration observations (tasks 3-5) x 2 noise seeds (search);
eval = evaluation observations (tasks 0-2) x 4 noise seeds (final comparison).
Cells: group (q, kv, o, gate, up, down) x depth block (0-5, 3 layers each) x stage (0-5, 6, 7, 8, 9); missing cells = 4 bits.
Usage: search_worker.py <worker_id>
"""

import json
import os
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from rbcq import rbcq  # noqa: E402

WID = int(sys.argv[1])
sys.argv = sys.argv[:1] + ["./vla_models/pi05_libero_finetuned"]
SUITES = "libero_spatial,libero_object,libero_goal,libero_10"
exec(open(Path(__file__).with_name("exact_design.py")).read().split("def timeit")[0]
     .replace('suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"', f'suite = "{SUITES}"')
     .replace('task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]', "task_ids = list(range(6))"))

TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
MOD_GROUP = {"q_proj": "q", "k_proj": "kv", "v_proj": "kv", "o_proj": "o", "gate_proj": "gate", "up_proj": "up", "down_proj": "down"}
STAGE_STEPS = {"0-5": range(0, 6), "6": [6], "7": [7], "8": [8], "9": [9]}
named = [(int(n.split(".")[0]), MOD_GROUP[n.split(".")[-1]], m)
         for n, m in model.paligemma_with_expert.gemma_expert.model.layers.named_modules() if n.split(".")[-1] in TARGETS]
bank = {"bf16": [m.weight.data.clone() for _, _, m in named]}
with torch.no_grad():
    rec = [rbcq(m.weight.data.float(), 1.75, 0) for _, _, m in named]
    for b in (2, 3, 4):
        bank[b] = [r[b].to(m.weight.dtype) for r, (_, _, m) in zip(rec, named)]
del rec
cur = [None] * len(named)


def apply(bits):
    with torch.no_grad():
        for i, b in enumerate(bits):
            if cur[i] != b:
                named[i][2].weight.data.copy_(bank[b][i])
                cur[i] = b


def plan_of(alloc):
    plan = [[4] * len(named) for _ in range(STEPS)]
    for k, b in alloc.items():
        g, blk, st = k.split("|")
        idx = [i for i, (L, gg, _) in enumerate(named) if gg == g and L // 3 == int(blk)]
        for s in STAGE_STEPS[st]:
            for i in idx:
                plan[s][i] = b
    return plan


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


BF = [["bf16"] * len(named) for _ in range(STEPS)]
REF = {k: finals(p, BF) for k, p in SETS.items()}
jobs, results = Path(f"eval_logs/quant7/jobs/w{WID}"), Path("eval_logs/quant7/results")
jobs.mkdir(parents=True, exist_ok=True)
results.mkdir(parents=True, exist_ok=True)
(Path("eval_logs/quant7") / f"ready_w{WID}").write_text(str(time.time()))
print(f"[w{WID}] ready", flush=True)
while True:
    pending = sorted(jobs.glob("*.json"))
    if not pending:
        if (Path("eval_logs/quant7") / "STOP").exists():
            break
        time.sleep(0.5)
        continue
    for jf in pending:
        try:
            job = json.loads(jf.read_text())
        except json.JSONDecodeError:
            continue  # still being written
        t0 = time.time()
        e = (finals(SETS[job["set"]], plan_of({k: int(v) for k, v in job["alloc"].items()})) - REF[job["set"]]).abs().mean().item()
        tmp = results / f".{job['id']}.tmp"
        tmp.write_text(json.dumps({"id": job["id"], "err": e, "secs": time.time() - t0, "worker": WID}))
        os.replace(tmp, results / f"{job['id']}.json")
        jf.unlink()
print(f"[w{WID}] stop", flush=True)
