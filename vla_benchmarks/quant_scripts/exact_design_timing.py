"""User's exact proposal on a real LIBERO observation:

  steps 1..P : all 50 action tokens (normal)
  after step P: keep tokens 1..K; tokens K+1..50 stop being computed, but their K/V from step P stay
                in the cache so kept tokens still attend to them
  steps P+1..10: only K tokens are run

Compares latency and action deviation against the normal 50x10 run (same noise), against a
"hard drop" variant (no cached K/V), and against natural seed-to-seed variation.
"""

import sys
import time
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from lerobot.configs.policies import PreTrainedConfig
from lerobot.envs import close_envs, make_env, make_env_pre_post_processors, preprocess_observation
from lerobot.envs.configs import LiberoEnv
from lerobot.envs.utils import NEW_ROLLOUT_OPTION
from lerobot.policies import make_policy, make_pre_post_processors
from lerobot.policies.common.vla_utils import clone_past_key_values, make_att_2d_masks
from lerobot.policies.pi05.modeling_pi05 import prepare_attention_masks_4d
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

path = sys.argv[1]
suite = sys.argv[2] if len(sys.argv) > 2 else "libero_object"
task_ids = [int(x) for x in (sys.argv[3] if len(sys.argv) > 3 else "0,1,2").split(",")]
dev = "cuda"
FULL, STEPS = 50, 10

policy_cfg = PreTrainedConfig.from_pretrained(path)
policy_cfg.pretrained_path = Path(path)
policy_cfg.device = dev
env_cfg = LiberoEnv(task=suite, task_ids=task_ids)
policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg).eval()
model = policy.model
cfg = model.config
pre, _ = make_pre_post_processors(
    policy_cfg=policy_cfg, pretrained_path=policy_cfg.pretrained_path,
    preprocessor_overrides={"device_processor": {"device": dev}},
)
env_pre, _ = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=policy_cfg)

envs = make_env(env_cfg, n_envs=1, use_async_envs=False)
observations = []
for tg, group in envs.items():
    for tid, env in group.items():
        obs, _ = env.reset(seed=[0], options={NEW_ROLLOUT_OPTION: True})
        raw = preprocess_observation(obs)
        raw["task"] = list(env.call("task_description"))
        observations.append((f"{tg}[{tid}]", raw))
close_envs(envs)


def sync():
    torch.cuda.synchronize()


@torch.no_grad()
def prefix(batch):
    images, img_masks = policy._preprocess_images(batch)
    states, state_masks = policy._prepare_memory_states(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks, states, state_masks)
    a4d = prepare_attention_masks_4d(make_att_2d_masks(pad, att))
    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"
    _, pkv = model.paligemma_with_expert.forward(
        attention_mask=a4d, position_ids=torch.cumsum(pad, dim=1) - 1,
        past_key_values=None, inputs_embeds=[embs, None], use_cache=True,
    )
    return pad, pkv


@torch.no_grad()
def expert_step(pad, cache, x, t, n_cached_actions):
    """Velocity for the K tokens in x. Keys = prefix | n_cached_actions frozen action K/V | x itself."""
    k = x.shape[1]
    cfg.chunk_size = k  # embed_suffix builds its block mask from chunk_size
    emb, spad, satt, adarms = model.embed_suffix(x, torch.full((1,), t, device=dev))
    plen = pad.shape[1]
    mask = torch.cat(
        [
            pad[:, None, :].expand(1, k, plen),
            torch.ones(1, k, n_cached_actions, dtype=torch.bool, device=dev),
            make_att_2d_masks(spad, satt),
        ],
        dim=2,
    )
    pos = pad.sum(-1)[:, None] + torch.cumsum(spad, dim=1) - 1
    model.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"
    c = clone_past_key_values(cache)  # the expert forward appends this step's K/V to c
    out, _ = model.paligemma_with_expert.forward(
        attention_mask=prepare_attention_masks_4d(mask), position_ids=pos,
        past_key_values=c, inputs_embeds=[None, emb], use_cache=False, adarms_cond=[None, adarms],
    )
    return model.action_out_proj(out[1][:, -k:].float()), c


def keep_cached_tail(c, plen, keep):
    """prefix K/V + K/V of action tokens keep..49 from this step (drops the kept tokens' own K/V)."""
    return DynamicCache(tuple(
        (
            torch.cat([kk[:, :, :plen], kk[:, :, plen + keep : plen + FULL]], dim=2),
            torch.cat([vv[:, :, :plen], vv[:, :, plen + keep : plen + FULL]], dim=2),
            sw,
        )
        for kk, vv, sw in c
    ))


@torch.no_grad()
def run(pad, pkv, noise, mode="full", keep=FULL, probe=2):
    dt = -1.0 / STEPS
    x = noise.clone()
    plen = pad.shape[1]
    cache, n_cached = pkv, 0
    for s in range(STEPS):
        t = 1.0 + s * dt
        if s < probe or mode == "full":
            v, c = expert_step(pad, pkv, x, t, 0)
            if s == 0 and mode == "full":
                n = c.layers[0].keys.shape[2] if hasattr(c, "layers") else c[0][0].shape[2]
                assert n == plen + x.shape[1], f"cache not appended: {n}"
            x = x + dt * v
            if s == probe - 1 and mode != "full":
                if mode == "proposal":  # keep step-P K/V of the tokens that stop being computed
                    cache, n_cached = keep_cached_tail(c, plen, keep), FULL - keep
                x = x[:, :keep]
        else:
            v, _ = expert_step(pad, cache, x, t, n_cached)
            x = x + dt * v
    return x[:, :keep]


def timeit(fn, warmup=3, iters=20):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(iters):
        sync(); t0 = time.perf_counter(); fn(); sync()
        ts.append((time.perf_counter() - t0) * 1000)
    return sorted(ts)[len(ts) // 2]


KEEP, PROBE, H = 23, 2, 18  # H: tokens compared (the "18 we expect to execute")
print(f"\nkeep={KEEP}, probe step={PROBE}, compare first {H} tokens; units = normalized action (std units)")
seeds = list(range(8))
for name, raw in observations:
    batch = pre(env_pre(dict(raw)))
    with torch.inference_mode():
        pad, pkv = prefix(batch)
        noises = [torch.randn(1, FULL, cfg.max_action_dim, device=dev, generator=torch.Generator(dev).manual_seed(s)) for s in seeds]
        # sanity: my full loop == the policy's own sample_actions with the same noise
        cfg.chunk_size = FULL
        ref = model.sample_actions(*policy._preprocess_images(batch), batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK], noise=noises[0].clone())
        full = [run(pad, pkv, n, "full") for n in noises]
        prop = [run(pad, pkv, n, "proposal", KEEP, PROBE) for n in noises]
        drop = [run(pad, pkv, n, "drop", KEEP, PROBE) for n in noises]
    D = 7  # real action dims
    err = lambda a, b: (a[:, :H, :D] - b[:, :H, :D]).abs().mean().item()
    sanity = err(ref, full[0])
    e_prop = sum(err(p, f) for p, f in zip(prop, full)) / len(seeds)
    e_drop = sum(err(d, f) for d, f in zip(drop, full)) / len(seeds)
    e_seed = sum(err(full[i], full[j]) for i in seeds for j in seeds if i < j) / (len(seeds) * (len(seeds) - 1) / 2)
    per_tok = torch.stack([(p[0, :KEEP, :D] - f[0, :KEEP, :D]).abs().mean(-1) for p, f in zip(prop, full)]).mean(0)
    print(f"\n[{name}] {raw['task'][0]!r}")
    print(f"  sanity |mine - sample_actions|       : {sanity:.2e}")
    print(f"  proposal (cached K/V) vs full, same noise: {e_prop:.4f}")
    print(f"  hard drop (no K/V)    vs full, same noise: {e_drop:.4f}")
    print(f"  full vs full, different noise (natural)  : {e_seed:.4f}")
    print("  proposal error by token idx 1..23:", " ".join(f"{v:.3f}" for v in per_tok.tolist()))

# numerical floor: same noise, my full loop twice
with torch.inference_mode():
    a = run(pad, pkv, noises[0], "full"); b = run(pad, pkv, noises[0], "full")
print(f"\nfloor |full - full| same noise, same code: {(a[:, :H, :7] - b[:, :H, :7]).abs().mean().item():.2e}")

# latency: interleaved rounds, shuffled order
import random
modes = {
    "full 50x10": lambda: run(pad, pkv, n0, "full"),
    "proposal 50x2+23x8 (cached K/V)": lambda: run(pad, pkv, n0, "proposal", KEEP, PROBE),
    "hard drop 50x2+23x8": lambda: run(pad, pkv, n0, "drop", KEEP, PROBE),
    "23x10 (no probe)": lambda: run(pad, pkv, n0[:, :KEEP], "full"),
}
n0 = noises[0]
res = {m: [] for m in modes}
with torch.inference_mode():
    t_pre = timeit(lambda: prefix(batch))
    for rnd in range(6):
        order = list(modes); random.shuffle(order)
        for m in order:
            res[m].append(timeit(modes[m], warmup=3, iters=15))
print(f"prefix {t_pre:.1f} ms")
for m, v in res.items():
    v = sorted(v)
    print(f"{m:34s} denoise median {v[len(v)//2]:6.1f} ms  (min {v[0]:6.1f}, max {v[-1]:6.1f})")
