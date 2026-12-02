"""Frame-to-frame VLM input deltas on RoboCasa (feasibility of temporal delta compute for the VLM / vision encoder).

lerobot-eval of pi0.5 RoboCasa, unmodified closed loop (state / action reorder as collect_robocasa.py --reorder, the
default 50-action execution horizon, 10 denoising steps). Independently of the policy's own inferences, every STRIDE (5)
env steps a SHADOW prefix forward (SigLIP vision tower + projector + Gemma-2B VLM over the 968-token prefix) is run on
the current observation; it uses no randomness and does not touch the action queue, so the rollout is the base rollout.

For every linear layer of the prefix path (input shared by q/k/v counted once, by gate/up once) the INPUT activation of
the shadow forward is kept for the last GAPS[-1] / STRIDE frames; for each gap g in GAPS env steps the delta
D = X_t - X_{t-g} is summarized:
  rel    ||D||_F / ||X_t||_F
  8-bit grid: per input channel c, step s_c = max_tokens(|X_t|, |X_{t-g}|)[c] / 127 (scale shared by the pair; per input
  channel scales can be folded into the weights), Dq = round(X_t / s) - round(X_{t-g} / s) (integer delta on the grid)
  z0 / z2 / z4  fraction of elements with Dq == 0 / |Dq| <= 1 (2-bit signed) / |Dq| <= 7 (4-bit signed)
  t0 / t2 / t4  fraction of TOKENS whose whole Dq row satisfies the same (token can be skipped / sent in 2 / 4 bit)
Regions: vision layers over the 3 x 256 patch tokens; VLM layers separately over image tokens (0:768) and text tokens
(768: valid length, position aligned; the state is part of the prompt, so text length can shift).
Pixels: mean |dpixel| (0-255) and fraction of 14x14 patches with max |dpixel| <= 2, per camera.
This is the IDEAL delta (both frames computed exactly); a real delta datapath accumulates rounding, so it is an upper
bound on sparsity.
Output: <output_dir>/vlm_delta.npz (one row per shadow frame: episode, step, task, stats[name][gap] arrays), saved
after every episode; success from eval_info.json.
usage (RoboCasa venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g>,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/vlm_delta_robocasa.py --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa \
    --policy.compile_model=false --policy.device=cuda:0 --env.type=robocasa --env.task=OpenDrawer \
    "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 --eval.n_episodes=4 \
    --eval.use_async_envs=false --seed=5000 --output_dir=eval_logs/vlm_delta/part0
"""

import atexit
import collections
import sys

import numpy as np
import torch

import lerobot.policies.pi05.modeling_pi05 as mp
from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks, prepare_attention_masks_4d
from lerobot.scripts import lerobot_eval
from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
STRIDE = 5
GAPS = (5, 10, 25, 50)
HIST = GAPS[-1] // STRIDE
N_IMG = 768
STATE_ENV_TO_MODEL = [7, 8, 9, 10, 11, 12, 13, 0, 1, 2, 3, 4, 5, 6, 14, 15]
ACTION_MODEL_TO_ENV = [7, 8, 9, 10, 11, 0, 1, 2, 3, 4, 5, 6]
METRICS = ("rel", "z0", "z2", "z4", "t0", "t2", "t4")
ST = {"policy": None, "episode": -1, "step": 0, "task": "", "shadow": False, "cur": {}, "hist": collections.deque(),
      "rows": [], "nlang": 0}


# ---------------------------------------------------------------- hooks
def _hook(name):
    def pre(mod, args):
        if ST["shadow"]:
            x = args[0].detach().reshape(-1, args[0].shape[-1])
            ST["cur"].setdefault(name, []).append(x.to(torch.float16) if x.dtype == torch.float32 else x)
    return pre


def install_hooks(policy):
    pg = policy.model.paligemma_with_expert.paligemma
    for i, L in enumerate(pg.model.vision_tower.vision_model.encoder.layers):
        for sub, mod in (("qkv", L.self_attn.q_proj), ("o", L.self_attn.out_proj), ("fc1", L.mlp.fc1), ("fc2", L.mlp.fc2)):
            mod.register_forward_pre_hook(_hook(f"vis{i:02d}.{sub}"))
    pg.model.multi_modal_projector.linear.register_forward_pre_hook(_hook("proj"))
    for i, L in enumerate(pg.model.language_model.layers):
        for sub, mod in (("qkv", L.self_attn.q_proj), ("o", L.self_attn.o_proj), ("gateup", L.mlp.gate_proj),
                         ("down", L.mlp.down_proj)):
            mod.register_forward_pre_hook(_hook(f"lm{i:02d}.{sub}"))


# ---------------------------------------------------------------- stats
def delta_stats(a, b):
    """a = X_t, b = X_{t-g}, (tokens, channels) -> dict of METRICS."""
    a, b = a.float(), b.float()
    d = a - b
    rel = (d.norm() / a.norm().clamp_min(1e-12)).item()
    s = torch.maximum(a.abs().amax(0), b.abs().amax(0)).clamp_min(1e-12) / 127.0
    dq = (torch.round(a / s) - torch.round(b / s)).abs()
    out = {"rel": rel}
    for k, lim in (("0", 0), ("2", 1), ("4", 7)):
        ok = dq <= lim
        out["z" + k] = ok.float().mean().item()
        out["t" + k] = ok.all(1).float().mean().item()
    return out


def frame_stats(cur, prev):
    st = {}
    for name, x in cur.items():
        y = prev[name]
        if name.startswith("lm"):
            n = min(ST["nlang"], prev["_nlang"])
            st[name + "@img"] = delta_stats(x[:N_IMG], y[:N_IMG])
            st[name + "@txt"] = delta_stats(x[N_IMG:N_IMG + n], y[N_IMG:N_IMG + n])
        elif not name.startswith("_"):
            st[name] = delta_stats(x, y)
    for c in range(3):
        a, b = cur["_pix"][c], prev["_pix"][c]
        dd = (a - b).abs()                                             # (3, 224, 224), 0-255
        p = dd.amax(0).reshape(16, 14, 16, 14).amax((1, 3))
        st[f"pix{c}"] = {"mad": dd.mean().item(), "patch_le2": (p <= 2).float().mean().item()}
    return st


@torch.no_grad()
def shadow(batch):
    policy = ST["policy"]
    model = policy.model
    images, img_masks = policy._preprocess_images(batch)
    tokens, masks = batch[OBS_LANGUAGE_TOKENS], batch[OBS_LANGUAGE_ATTENTION_MASK]
    ST["cur"] = {}
    ST["shadow"] = True
    try:
        embs, pad, att = model.embed_prefix(images, img_masks, tokens, masks)
        att4 = prepare_attention_masks_4d(make_att_2d_masks(pad, att))
        model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"  # noqa: SLF001
        model.paligemma_with_expert.forward(attention_mask=att4, position_ids=torch.cumsum(pad, 1) - 1,
                                            past_key_values=None, inputs_embeds=[embs, None], use_cache=False)
    finally:
        ST["shadow"] = False
    cur = {k: (torch.cat(v, 0) if len(v) > 1 else v[0]) for k, v in ST["cur"].items()}
    ST["nlang"] = int(masks[0].sum().item())
    cur["_nlang"] = ST["nlang"]
    cur["_pix"] = [((im[0].float() + 1) * 127.5).round() for im in images]
    row = {"episode": ST["episode"], "step": ST["step"], "task": ST["task"], "nlang": ST["nlang"], "gaps": {}}
    hist = ST["hist"]
    for g in GAPS:
        k = g // STRIDE
        if len(hist) >= k:
            row["gaps"][g] = frame_stats(cur, hist[-k])
    ST["rows"].append(row)
    hist.append(cur)
    while len(hist) > HIST:
        hist.popleft()


# ---------------------------------------------------------------- lerobot-eval wiring
_orig_make = lerobot_eval.make_pre_post_processors


class _Pre:
    def __init__(self, pre):
        self._pre = pre

    def __call__(self, obs):
        obs = {**obs, "observation.state": obs["observation.state"][..., STATE_ENV_TO_MODEL]}
        out = self._pre(obs)
        ST["task"] = obs["task"][0] if isinstance(obs.get("task"), (list, tuple)) else str(obs.get("task"))
        if ST["step"] % STRIDE == 0 and ST["policy"] is not None:
            shadow(out)
        ST["step"] += 1
        return out

    def __getattr__(self, name):
        return getattr(self._pre, name)


class _Post:
    def __init__(self, post):
        self._post = post

    def __call__(self, action):
        return self._post(action)[..., ACTION_MODEL_TO_ENV]

    def __getattr__(self, name):
        return getattr(self._post, name)


def make_pre_post_processors(*a, **k):
    pre, post = _orig_make(*a, **k)
    return _Pre(pre), _Post(post)


lerobot_eval.make_pre_post_processors = make_pre_post_processors
_orig_reset = mp.PI05Policy.reset


def reset(self, *a, **k):
    if ST["policy"] is None:
        ST["policy"] = self
        install_hooks(self)
    if ST["episode"] >= 0 and ST["step"] > 0:
        dump()
    ST["episode"] += 1
    ST["step"] = 0
    ST["hist"].clear()
    return _orig_reset(self, *a, **k)


mp.PI05Policy.reset = reset


@atexit.register
def dump():
    rows = [r for r in ST["rows"] if r["gaps"]]
    if not rows:
        return
    names = sorted(rows[-1]["gaps"][GAPS[0]])
    out = {"episode": np.array([r["episode"] for r in rows]), "step": np.array([r["step"] for r in rows]),
           "task": np.array([r["task"] for r in rows]), "nlang": np.array([r["nlang"] for r in rows]),
           "names": np.array(names), "gaps": np.array(GAPS)}
    for g in GAPS:
        for m in METRICS + ("mad", "patch_le2"):
            A = np.full((len(rows), len(names)), np.nan, np.float32)
            for i, r in enumerate(rows):
                s = r["gaps"].get(g)
                if s:
                    A[i] = [s[n].get(m, np.nan) for n in names]
            if not np.all(np.isnan(A)):
                out[f"{m}_g{g}"] = A
    np.savez_compressed(f"{OUTDIR}/vlm_delta.npz", **out)
    print(f"[vlm_delta] saved {len(rows)} shadow frames over {ST['episode'] + 1} episodes", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
