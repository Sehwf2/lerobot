"""Counterfactual diagnosis v2 (replay restore): from the same risky moment, which intervention rescues a failure?

v1 (cf_diagnose.py) restored only the MuJoCo state and the env timestep between branches; branches after the first one
then started with the robot controllers' internal state left over from the previous branch (the first branch, orig,
scored 53% vs 37-45% for noise resamples, which should be exchangeable with it). v2 rebuilds every branch by resetting
a fresh env with the same seed and replaying the exact executed action sequence up to the branch point (MuJoCo and the
controllers are deterministic), and runs orig both first and last (orig_last) as a restore check.
Original v1 description follows.

Counterfactual diagnosis: from the same risky moment, which intervention turns a failure into a success?

RoboCasa, pi0.5 RoboCasa (state / action reorder as collect_robocasa.py --reorder), 2 denoising steps, chunks of 50
executed fully (the best baseline, 49% on seed 4000). Own rollout loop (same observation pipeline as lerobot-eval:
preprocess_observation -> env processor -> policy preprocessor). At every inference the frozen attention-entropy
risk (train_focus_risk.py: per-head change of instruction-query -> image-key entropy since the previous inference) is
computed. At the first inference of an episode with risk >= threshold (70th pct of training scores), the MuJoCo state
(sim.get_state + env timestep) is saved and the episode is replayed to the end from that state in several branches:
  orig        same noise as the original inference (restore check + reference)
  resample_k  k = 1..3: different noise for this inference
  slow        original chunk, every action split into 2 half-size steps (ee / base motion halved, gripper kept)
  pause       original chunk, 10 zero-motion steps (gripper unchanged) inserted before the first open -> close command
After the modified chunk every branch continues with the unmodified policy (fresh noise per inference).
Per branch: task success, failed / held grasp events in the first 150 steps (gripper qpos: closed below 0.005 then
reopened above 0.03 = failed; 20 consecutive steps in 0.007-0.03 = held), steps used.
Output <out>/cf_results.jsonl (one line per branch point).
usage (RoboCasa venv): CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
  vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/cf_diagnose.py <out dir> <seed0> <n_episodes> <tasks>
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import transformers.models.gemma.modeling_gemma as mg

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import RoboCasaEnv as RoboCasaEnvConfig
from lerobot.envs.robocasa import RoboCasaEnv, convert_action
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.utils.constants import ACTION

OUT, SEED0, NEP, TASKS = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(",")
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[2]
MODEL = "/home/user/data/VLA/VLA_MODELS/pi05_robocasa"
REG = ("objaverse", "aigen", "lightwheel")
STEPS, H = 2, 50
RISK = json.load(open(ROOT / "eval_logs/focus_entropy/focus_risk_t2i_delta.json"))["model"]
THR = json.load(open(ROOT / "eval_logs/focus_entropy/focus_risk_threshold.json"))["threshold_top30"]
MU, SD, W, B = np.array(RISK["mu"]), np.array(RISK["sd"]), np.array(RISK["w"]), RISK["b"]
S_E2M = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
A_M2E = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
dev = "cuda:0"

# ---- policy
cfg = PreTrainedConfig.from_pretrained(MODEL)
cfg.pretrained_path = Path(MODEL)
cfg.device = dev
cfg.compile_model = False
env_cfg = RoboCasaEnvConfig(task=TASKS[0], obj_registries=list(REG))
policy = make_policy(cfg=cfg, env_cfg=env_cfg).eval()
pre, post = make_pre_post_processors(policy_cfg=cfg, pretrained_path=MODEL,
                                     preprocessor_overrides={"device_processor": {"device": dev}})
env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
TOK = next(s.input_tokenizer for s in pre.steps if getattr(s, "input_tokenizer", None) is not None)
lm = policy.model.paligemma_with_expert.paligemma.model.language_model
LAYERS = {id(l.self_attn): i for i, l in enumerate(lm.layers)}
NL, NH = len(lm.layers), lm.config.num_attention_heads
ST = {"cur": None, "ent": None, "force_noise": None, "last_noise": None}

_orig_eager = mg.eager_attention_forward


def _capture(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    out, w = _orig_eager(module, query, key, value, attention_mask, scaling, dropout, **kw)
    c = ST["cur"]
    li = LAYERS.get(id(module))
    if c is not None and li is not None:
        p = w[0][:, c["ins"]][:, :, c["img"]].float()
        p = p / p.sum(-1, keepdim=True).clamp_min(1e-30)
        h = -(p * torch.log(p.clamp_min(1e-30))).sum(-1) / math.log(max(p.shape[-1], 2))
        c["ent"][li] = h.mean(-1).cpu().numpy()
    return out, w


mg.eager_attention_forward = _capture
_orig_noise = mp.PI05Pytorch.sample_noise


def sample_noise(self, shape, device):
    n = ST["force_noise"] if ST["force_noise"] is not None else _orig_noise(self, shape, device)
    ST["force_noise"] = None
    ST["last_noise"] = n.clone()
    return n


mp.PI05Pytorch.sample_noise = sample_noise


@torch.no_grad()
def get_chunk(obs, task, noise=None):
    """raw env observation -> (H, 12) env-space actions; also sets ST['ent'] (VLM t2i entropy per head)"""
    o = preprocess_observation({"pixels": {k: v[None] for k, v in obs["pixels"].items()}, "agent_pos": obs["agent_pos"][None]})
    o["task"] = [task]
    o = env_pre(o)
    o["observation.state"] = o["observation.state"][..., S_E2M]
    b = pre(o)
    n_img = 256 * sum(1 for k in b if k.startswith("observation.images."))
    cleaned = task.strip().replace("_", " ").replace("\n", " ")
    n_ins = len(TOK(f"Task: {cleaned},", add_special_tokens=True)["input_ids"])
    n_head = len(TOK("Task:", add_special_tokens=True)["input_ids"])
    ST["cur"] = {"img": torch.arange(n_img, device=dev), "ins": torch.arange(n_img + n_head, n_img + n_ins - 1, device=dev),
                 "ent": np.full((NL, NH), np.nan, np.float32)}
    ST["force_noise"] = noise
    chunk = policy.predict_action_chunk(b, num_steps=STEPS)[:, :H]                 # (1, H, 12) model space
    ST["ent"] = ST["cur"]["ent"].reshape(-1)
    ST["cur"] = None
    a = post(chunk)[..., A_M2E]
    a = env_post({ACTION: a})[ACTION]
    return a[0].float().cpu().numpy()


def step(env, a):
    """RoboCasaEnv.step without its auto-reset on success (a reset would replace the MuJoCo model and break the
    state restore of the next branch)"""
    raw, rew, done, trunc, info = env._env.step(convert_action(a.astype(np.float32)))
    return env._format_raw_obs(raw), bool(info.get("success", False)), bool(done)


def risk_of(ent, prev):
    return float(((ent - prev - MU) / SD) @ W + B) if prev is not None else float("nan")


def replay(task, seed, actions):
    """fresh env, same seed, replay the executed actions -> (env, obs) at the branch point"""
    env = RoboCasaEnv(task=task, obj_registries=REG)
    obs, _ = env.reset(seed=seed)
    for a in actions:
        obs, _, _ = step(env, a)
    return env, obs


def transform(chunk, kind):
    if kind == "slow":
        out = []
        for a in chunk:
            h = a.copy()
            h[0:4] *= 0.5
            h[5:11] *= 0.5
            out += [h, h.copy()]
        return np.array(out)
    if kind == "pause":
        g = chunk[:, 11]
        j = next((i for i in range(1, len(g)) if g[i] > 0 >= g[i - 1]), None)
        if j is None:
            return chunk
        hold = chunk[j - 1].copy()
        hold[0:4] = 0
        hold[5:11] = 0
        return np.concatenate([chunk[:j], np.repeat(hold[None], 10, 0), chunk[j:]])
    return chunk


def run(env, obs, task, t, max_steps, first_actions=None, rng_seed=0):
    """continue the episode from obs at env step t; returns success, grasp events, steps, per-step gripper qpos"""
    torch.manual_seed(rng_seed)
    queue = list(first_actions) if first_actions is not None else []
    grip = []
    while t < max_steps:
        if not queue:
            queue = list(get_chunk(obs, task))
        obs, ok, done = step(env, queue.pop(0))
        t += 1
        grip.append(float(obs["agent_pos"][14]))
        if ok:
            return True, grip, t
        if done:
            break
    return False, grip, t


def grasp_events(g, n=150):
    g = np.array(g[:n])
    failed = int(sum(1 for i in range(1, len(g)) if g[i] > 0.03 and g[:i][-30:].min(initial=1) < 0.005
                     and g[i - 1] <= 0.03))
    run_, held = 0, 0
    for x in g:
        run_ = run_ + 1 if 0.007 < x < 0.03 else 0
        held = held or run_ >= 20
    return failed, int(held)


BR = ["orig", "resample_1", "resample_2", "resample_3", "slow", "pause", "orig_last"]
fout = open(OUT / "cf_results.jsonl", "a")
t0 = time.time()
for ep in range(NEP):
    task = TASKS[ep % len(TASKS)]
    seed = SEED0 + ep
    env = RoboCasaEnv(task=task, obj_registries=REG)
    obs, _ = env.reset(seed=seed)
    instr = env.task_description
    max_steps = env._max_episode_steps
    t, prev, queue, branched, main_success, executed = 0, None, [], False, False, []
    while t < max_steps:
        if not queue:
            chunk = get_chunk(obs, instr)
            noise0 = ST["last_noise"].clone()
            r = risk_of(ST["ent"], prev)
            prev = ST["ent"]
            if not math.isnan(r) and r >= THR and t >= 50:
                env.close()
                rec = {"task": task, "seed": seed, "instr": instr, "t": t, "risk": round(r, 3), "branches": {},
                       "restore_check_max_abs": {}}
                for k, name in enumerate(BR):
                    benv, o = replay(task, seed, executed)
                    base = name.replace("_last", "")
                    noise = noise0 if base in ("orig", "slow", "pause") else torch.randn(
                        noise0.shape, generator=torch.Generator().manual_seed(1000 * seed + k)).to(noise0.device, noise0.dtype)
                    c = get_chunk(o, instr, noise=noise)
                    if base == "orig":
                        rec["restore_check_max_abs"][name] = round(float(np.abs(c - chunk).max()), 6)
                    c = transform(c, base)
                    ok, g, tt = run(benv, o, instr, t, max_steps + (H if base in ("slow", "pause") else 0),
                                    first_actions=c, rng_seed=seed * 10 + (0 if base == "orig" else k))
                    f, h = grasp_events(g)
                    rec["branches"][name] = {"success": ok, "failed_grasps": f, "held": h, "steps": tt}
                    benv.close()
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                print(f"[cf2] ep {ep} {task} t={t} risk={r:.2f} " + " ".join(
                    f"{n}:{int(v['success'])}" for n, v in rec["branches"].items())
                    + f" | restore {rec['restore_check_max_abs']} | {(time.time() - t0) / 60:.1f} min", flush=True)
                branched = True
                break
            queue = list(chunk)
        a = queue.pop(0)
        obs, ok, done = step(env, a)
        executed.append(a)
        t += 1
        if ok:
            main_success = True
            break
        if done:
            break
    if not branched:
        fout.write(json.dumps({"task": task, "seed": seed, "branch_point": None, "success_no_branch": main_success}) + "\n")
        fout.flush()
        print(f"[cf2] ep {ep} {task}: no risky moment (success {main_success})", flush=True)
        env.close()
