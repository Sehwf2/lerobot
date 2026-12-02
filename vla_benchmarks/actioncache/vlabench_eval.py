"""VLABench evaluation of lerobot pi0.5 with / without ActionCache, following the ActionCache paper's protocol.

Episodes come from VLABench's official Evaluator.evaluate_single_episode: seed-defined episodes (np/random seeded
with `seed`, env rebuilt with random_init=True, run_mode="eval"), max_substeps=1, per-task max_episode_length from
task_config.json (default 200), success / progress / intention scores. The agent mirrors the official openpi
VLABench client (Shiduo-zh/openpi@pi05 examples/vlabench/eval.py): cameras (image, second_image, wrist) =
rgb[2], rgb[0], rgb[3]; state = (pos - [0,-0.4,0.78], euler(quat), gripper); target pos += robot_frame;
gripper >= 0.1 -> open. Execution horizon 10 = the paper's (Table 5; the client's default is 5).

Paper protocol (Sec. 4.1, App. B.3), as implemented here:
  * 10 primitive tasks, executed round-robin (episode i of every task, then i+1, ...) so the cache mixes all tasks
  * prefill: T_hit = 1 (never hit) on task-setting seeds disjoint from the test seeds, until the cache is full
  * test: fixed T_hit, starting from the prefilled cache (cache keeps updating: miss -> pending -> commit on success)
  * 4 noise-sampling seeds x 200 episodes (20 per task, test seeds 42+i as in the official evaluator)
ASSUMPTION: every noise seed restarts from the same prefilled cache snapshot (runs are independent).

usage (VLABench venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/actioncache/vlabench_eval.py --phase test --mode base --nfe 10 --noise_seed 0 --out <dir>
  ... --phase prefill --n_hit 1 --capacity 10000 --worker 0 --n_workers 2 --out <dir>   (then merge_prefill.py)
  ... --phase test --mode actioncache --n_hit 1 --t_hit 0.85 --cache_in <dir>/prefill_merged.pt --noise_seed 0
"""

import argparse
import collections
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from actioncache import ActionCacheConfig, CachedPI05Sampler  # noqa: E402

import types  # noqa: E402

import VLABench  # noqa: E402
import VLABench.robots  # noqa: E402,F401  (registers robots)
import VLABench.tasks  # noqa: E402,F401  (registers tasks)

# VLABench/evaluation/__init__.py eagerly imports every bundled agent (OpenVLA wrapper needing transformers<5's
# AutoModelForVision2Seq, VLM API clients). Register empty package stubs so that only the official
# evaluator/base.py and policy/base.py load; their code is used unchanged.
_root = Path(VLABench.__file__).parent / "evaluation"
for _name, _dir in [("VLABench.evaluation", _root), ("VLABench.evaluation.evaluator", _root / "evaluator"),
                    ("VLABench.evaluation.model", _root / "model"), ("VLABench.evaluation.model.policy", _root / "model/policy")]:
    _m = types.ModuleType(_name)
    _m.__path__ = [str(_dir)]
    sys.modules[_name] = _m
from VLABench.tasks.hierarchical_tasks.primitive.base import PrimitiveTask  # noqa: E402

# Upstream bug: for some layouts (seen on select_book) the target entity is missing from `intention_distance`, so
# get_intention_score raises KeyError AFTER the episode finished and the official evaluator drops the episode (its
# success and progress are lost). Runtime patch: a missing entity scores intention 0; success / progress unaffected.
INTENTION_KEYERRORS = []
_orig_intention = PrimitiveTask.get_intention_score_to_entity


def _safe_intention(self, physics, entity_name, threshold=0.2, discrete=False):
    try:
        return _orig_intention(self, physics, entity_name, threshold, discrete)
    except KeyError:
        INTENTION_KEYERRORS.append(entity_name)
        return 0


PrimitiveTask.get_intention_score_to_entity = _safe_intention
from VLABench.configs import name2config  # noqa: E402
from VLABench.evaluation.evaluator.base import Evaluator  # noqa: E402
from VLABench.evaluation.model.policy.base import Policy  # noqa: E402
from VLABench.utils.utils import find_key_by_value, quaternion_to_euler  # noqa: E402

from lerobot.configs.policies import PreTrainedConfig  # noqa: E402
from lerobot.envs.configs import VLABenchEnv  # noqa: E402
from lerobot.policies import make_policy, make_pre_post_processors  # noqa: E402

PAPER_TASKS = ["add_condiment", "insert_flower", "select_book", "select_chemistry_tube", "select_drink",
               "select_fruit", "select_mahjong", "select_painting", "select_poker", "select_toy"]

p = argparse.ArgumentParser()
p.add_argument("--model", default="vla_models/pi05_vlabench_primitive")
p.add_argument("--phase", choices=["prefill", "test"], required=True)
p.add_argument("--mode", choices=["base", "actioncache"], default="actioncache")
p.add_argument("--nfe", type=int, default=10, help="base model NFE (default 10)")
p.add_argument("--n_hit", type=int, default=1)
p.add_argument("--t_hit", type=float, default=0.85)
p.add_argument("--capacity", type=int, default=10000)
p.add_argument("--policy", default="lru")
p.add_argument("--pad_fill", default="zeros", choices=["zeros", "t_noise", "noise"])
p.add_argument("--tasks", default=",".join(PAPER_TASKS))
p.add_argument("--episodes", type=int, default=20, help="episodes per task (test: 20 -> 200 per noise seed)")
p.add_argument("--seed_base", type=int, default=None, help="task-setting seed of episode 0 (test 42, prefill 100000)")
p.add_argument("--noise_seed", type=int, default=0)
p.add_argument("--replan", type=int, default=10)
p.add_argument("--cache_in", default=None)
p.add_argument("--worker", type=int, default=0)
p.add_argument("--n_workers", type=int, default=1)
p.add_argument("--max_prefill_episodes", type=int, default=100000)
p.add_argument("--out", required=True)
args = p.parse_args()
tasks = args.tasks.split(",")
seed_base = args.seed_base if args.seed_base is not None else (100000 if args.phase == "prefill" else 42)
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)
tag = (f"{args.phase}_{args.mode}_" + (f"nfe{args.nfe}" if args.mode == "base" else
       f"nhit{args.n_hit}_thit{args.t_hit}_C{args.capacity}_{args.policy}") +
       (f"_w{args.worker}of{args.n_workers}" if args.phase == "prefill" else f"_noise{args.noise_seed}"))
dev = "cuda"

# ---- policy -------------------------------------------------------------------------------------------------
policy_cfg = PreTrainedConfig.from_pretrained(args.model)
policy_cfg.pretrained_path = Path(args.model)
policy_cfg.device = dev
policy = make_policy(cfg=policy_cfg, env_cfg=VLABenchEnv()).eval()
pre, post = make_pre_post_processors(policy_cfg=policy_cfg, pretrained_path=policy_cfg.pretrained_path,
                                     preprocessor_overrides={"device_processor": {"device": dev}})
if args.mode == "base":
    policy.model.config.num_inference_steps = args.nfe
    ac_cfg = None
else:
    # prefill: T_hit = 1 means "never hit" (cosine <= 1); inf avoids float ties. Each of n prefill workers fills
    # capacity/n entries, so the merged cache is exactly full.
    cap = -(-args.capacity // args.n_workers) if args.phase == "prefill" else args.capacity
    ac_cfg = ActionCacheConfig(n_hit=args.n_hit, t_hit=float("inf") if args.phase == "prefill" else args.t_hit,
                               capacity=cap, policy=args.policy, pad_fill=args.pad_fill)
sampler = CachedPI05Sampler(policy, ac_cfg)
if args.cache_in and sampler.cache is not None:
    sampler.cache.load_state_dict(torch.load(args.cache_in, weights_only=False))
    print(f"[cache] loaded {sampler.cache.size} entries from {args.cache_in}", flush=True)
torch.manual_seed(args.noise_seed)

from transformers import AutoTokenizer  # noqa: E402

from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # noqa: E402

TOK = AutoTokenizer.from_pretrained(str(Path(args.model) / "tokenizer"))
MAX_TOK = policy.config.tokenizer_max_length  # 200


def openpi_prompt(batch_t, task: str):
    """The checkpoint was trained by openpi with pi05 + discrete_state_input=False, whose PaligemmaTokenizer encodes
    BOS + cleaned task, then "\\n" separately, right-padded to max_len (no 'Task:/State:/Action:' template).
    Replaces the language tokens produced by lerobot's preprocessor (verified id-identical to openpi's sentencepiece)."""
    c = task.strip().replace("_", " ").replace("\n", " ")
    ids = (TOK(c, add_special_tokens=True)["input_ids"] + TOK("\n", add_special_tokens=False)["input_ids"])[:MAX_TOK]
    n = len(ids)
    tok = torch.zeros(1, MAX_TOK, dtype=torch.long)
    tok[0, :n] = torch.tensor(ids)
    mask = torch.zeros(1, MAX_TOK, dtype=torch.bool)
    mask[0, :n] = True
    batch_t[OBS_LANGUAGE_TOKENS] = tok.to(batch_t[OBS_LANGUAGE_TOKENS].device)
    batch_t[OBS_LANGUAGE_ATTENTION_MASK] = mask.to(batch_t[OBS_LANGUAGE_ATTENTION_MASK].device)
    return batch_t


class Pi05Agent(Policy):
    """Official openpi VLABench client logic, with the lerobot pi0.5 policy in-process."""

    def __init__(self):
        self.plan = collections.deque()
        self.log = []

    def reset(self):
        self.plan.clear()
        self.log = []

    @property
    def name(self):
        return "pi05_actioncache"

    @property
    def control_mode(self):
        return "ee"

    @torch.no_grad()
    def predict(self, obs, **kwargs):
        if len(self.plan) == 0:
            second_image, _, image, wrist = obs["rgb"]
            state = obs["ee_state"]
            pos, quat, grip = np.array(state[:3], dtype=np.float64), state[3:7], state[-1]
            pos -= np.array([0, -0.4, 0.78])
            st7 = np.concatenate([pos, quaternion_to_euler(quat), np.array(grip).reshape(-1)])
            img = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float() / 255.0
            batch = {"observation.images.image": img(image), "observation.images.second_image": img(second_image),
                     "observation.images.wrist_image": img(wrist),
                     "observation.state": torch.from_numpy(st7).float()[None], "task": [obs["instruction"]]}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            b = openpi_prompt(pre(batch), obs["instruction"])
            chunk, st = sampler.predict_chunk(b)
            actions = post(chunk)[0].float().cpu().numpy()            # (H, 7) absolute, robot-base frame
            torch.cuda.synchronize()
            self.log.append({"hit": st.hit, "sim": round(st.sim, 5), "nfe": st.nfe, "emb": st.emb, "vlm": st.vlm,
                             "key": st.key, "lookup": st.lookup, "head": st.head,
                             "total": (time.perf_counter() - t0) * 1e3})
            assert len(actions) >= args.replan
            self.plan.extend(actions[: args.replan])
        a = self.plan.popleft()
        gripper = np.ones(2) * 0.04 if a[-1] >= 0.1 else np.zeros(2)
        return a[:3].copy() + obs["robot_frame"], a[3:6], gripper


evaluator = Evaluator(tasks=tasks, n_episodes=args.episodes, episode_config=None, max_substeps=1,
                      metrics=["success_rate", "intention_score", "progress_score"], save_dir=None)
agent = Pi05Agent()


def max_len(task):
    c = evaluator.task_configs.get(find_key_by_value(name2config, task), None) or {}
    return c.get("evaluation", {}).get("max_episode_length", 200)


def schedule():
    """Round-robin (episode index i over all tasks). Prefill: worker w takes i = w, w+n, ...; runs until full."""
    if args.phase == "test":
        for i in range(args.episodes):
            for t in tasks:
                yield i, t
    else:
        i = args.worker
        while i < args.max_prefill_episodes:
            for t in tasks:
                yield i, t
            i += args.n_workers


f = open(out / f"{tag}.jsonl", "w")
n_done = n_succ = 0
t_start = time.time()
for i, task in schedule():
    if args.phase == "prefill" and sampler.cache.full:
        break
    agent.reset()
    rec = {"task": task, "episode": i, "seed": seed_base + i}
    n_kerr = len(INTENTION_KEYERRORS)
    try:
        info = evaluator.evaluate_single_episode(agent, task, i, None, seed=seed_base + i, unnorm_key="primitive",
                                                 max_episode_length=max_len(task))
        rec.update(success=bool(info["success"]), progress=float(info["progress_score"]),
                   intention=float(info["intention_score"]), steps=int(info["consumed_step"]))
        if len(INTENTION_KEYERRORS) > n_kerr:
            rec["intention_keyerror"] = INTENTION_KEYERRORS[-1]
    except Exception as e:  # the official evaluate() drops crashed episodes; we log and exclude them the same way
        traceback.print_exc()
        rec.update(error=repr(e)[:300])
    committed = sampler.cache.end_episode(rec.get("success", False)) if sampler.cache is not None else 0
    L = agent.log
    rec.update(n_inf=len(L), n_hit=sum(x["hit"] for x in L), committed=committed,
               cache_size=sampler.cache.size if sampler.cache is not None else 0,
               inferences=[{k: (round(v, 3) if isinstance(v, float) else v) for k, v in x.items()} for x in L])
    f.write(json.dumps(rec) + "\n")
    f.flush()
    if "error" not in rec:
        n_done += 1
        n_succ += rec["success"]
    hits = sum(x["hit"] for x in L)
    print(f"[{tag}] ep {i} {task:22s} succ={rec.get('success')} steps={rec.get('steps')} inf={len(L)} hit={hits} "
          f"cache={rec['cache_size']} | SR {n_succ}/{n_done} | {(time.time() - t_start) / 60:.1f} min", flush=True)
f.close()
if sampler.cache is not None and args.phase == "prefill":
    torch.save(sampler.cache.state_dict(), out / f"{tag}.cache.pt")
    print(f"[cache] saved {sampler.cache.size} entries", flush=True)
print(f"[{tag}] done: SR {n_succ}/{n_done}", flush=True)
