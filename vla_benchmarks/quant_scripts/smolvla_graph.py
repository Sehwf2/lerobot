"""SmolVLA expert denoise step with CUDA graphs (removes Python / kernel-launch overhead), to see whether Picard's
batch-10 iteration still costs about the same as a batch-1 step once the launch overhead is gone.

step_static = VLAFlowMatching.embed_suffix + denoise_step with the suffix attention mask / positions precomputed
(embed_suffix builds its mask with torch.tensor(list), a host-to-device copy that CUDA graphs cannot capture); same math,
checked against model.denoise_step (eager). Timed (median, CUDA events): eager and graph step at batch 1 / 2 / 5 / 10,
and a graph of the whole sequential 10-step Euler loop (batch 1) as deployed.
Output eval_logs/picard/smolvla_graph.json
usage (idle GPU): CUDA_VISIBLE_DEVICES=<g> uv run --with num2words python vla_benchmarks/quant_scripts/smolvla_graph.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy, create_sinusoidal_pos_embedding, make_att_2d_masks

path = sys.argv[1] if len(sys.argv) > 1 else "./vla_models/smolvla_base"
dev, T = "cuda", 10
OUT = Path("eval_logs/picard")
cfg = PreTrainedConfig.from_pretrained(path)
cfg.load_vlm_weights = False
cfg.device = dev
policy = SmolVLAPolicy.from_pretrained(path, config=cfg).to(dev).eval()
m = policy.model
C = m.config
VE = m.vlm_with_expert


def timeit(fn, n=50, warm=10):
    for _ in range(warm):
        fn()
    torch.cuda.synchronize()
    ms = []
    for _ in range(n):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize(); ms.append(a.elapsed_time(b))
    return float(np.median(ms))


@torch.no_grad()
def prefix(B):
    h, w = C.resize_imgs_with_padding
    n_img = sum(1 for f in C.input_features.values() if str(f.type).endswith("VISUAL"))
    g = torch.Generator(device=dev).manual_seed(0)
    images = [(torch.rand(1, 3, h, w, device=dev, generator=g) * 2 - 1).expand(B, -1, -1, -1) for _ in range(n_img)]
    img_masks = [torch.ones(B, dtype=torch.bool, device=dev) for _ in range(n_img)]
    lang = torch.randint(0, 1000, (1, C.tokenizer_max_length), device=dev, generator=g).expand(B, -1)
    lang_m = torch.ones(B, C.tokenizer_max_length, dtype=torch.bool, device=dev)
    state = torch.randn(1, C.max_state_dim, device=dev, generator=g).expand(B, -1)
    embs, pad, att = m.embed_prefix(images, img_masks, lang, lang_m, state=state)
    _, pkv = VE.forward(attention_mask=make_att_2d_masks(pad, att), position_ids=torch.cumsum(pad, dim=1) - 1,
                        past_key_values=None, inputs_embeds=[embs, None], use_cache=C.use_cache)
    return pad, pkv


def static_mask_pos(pad):
    B, S, P = pad.shape[0], C.chunk_size, pad.shape[1]
    suffix_pad = torch.ones(B, S, dtype=torch.bool, device=dev)
    suffix_att = torch.ones(B, S, device=dev)
    full = torch.cat([pad[:, None, :].expand(B, S, P), make_att_2d_masks(suffix_pad, suffix_att)], dim=2)
    return full, torch.sum(pad, dim=-1)[:, None] + torch.cumsum(suffix_pad, dim=1) - 1


@torch.no_grad()
def step_static(pad, pkv, x, t, mask, pos):
    action_emb = m.action_in_proj(x)
    time_emb = create_sinusoidal_pos_embedding(t, VE.expert_hidden_size, C.min_period, C.max_period,
                                               device=x.device).type(action_emb.dtype)
    h = torch.cat([action_emb, time_emb[:, None, :].expand_as(action_emb)], dim=2)
    h = m.action_time_mlp_out(F.silu(m.action_time_mlp_in(h)))
    out, _ = VE.forward(attention_mask=mask, position_ids=pos, past_key_values=pkv, inputs_embeds=[None, h],
                        use_cache=C.use_cache)
    if pkv is not None:
        pkv.crop(pad.shape[1])
    return m.action_out_proj(out[1][:, -C.chunk_size:].to(torch.float32))


def graph_of(fn):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    return g, out


res = {"gpu": torch.cuda.get_device_name(), "use_cache": C.use_cache, "step_ms": {}, "check": {}}
with torch.no_grad():
    for B in (1, 2, 5, 10):
        pad, pkv = prefix(B)
        mask, pos = static_mask_pos(pad)
        x = torch.randn(B, C.chunk_size, C.max_action_dim, device=dev)
        t = torch.linspace(1.0, 0.1, T, device=dev)[:B] if B > 1 else torch.ones(1, device=dev)
        ref = m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=t)
        res["check"][f"static_vs_lerobot_b{B}"] = float((step_static(pad, pkv, x, t, mask, pos) - ref).abs().max())
        r = {"lerobot_eager": timeit(lambda: m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x,
                                                            timestep=t))}
        try:
            g, vs = graph_of(lambda: step_static(pad, pkv, x, t, mask, pos))
            g.replay(); torch.cuda.synchronize()
            res["check"][f"graph_vs_lerobot_b{B}"] = float((vs - ref).abs().max())
            r["graph"] = timeit(g.replay)
            del g
        except Exception as e:  # noqa: BLE001
            r["graph"] = None
            res["check"][f"graph_error_b{B}"] = repr(e)[:300]
        res["step_ms"][B] = r
        print(B, r, flush=True)
        if B == 1:                                            # whole sequential 10-step loop in one graph
            x0 = torch.randn(1, C.chunk_size, C.max_action_dim, device=dev)
            ts = [torch.full((1,), 1.0 - i / T, device=dev) for i in range(T)]

            def loop():
                xx = x0
                for i in range(T):
                    xx = xx - (1.0 / T) * step_static(pad, pkv, xx, ts[i], mask, pos)
                return xx
            try:
                g, xs = graph_of(loop)
                res["sequential10_graph_ms"] = timeit(g.replay)
                res["sequential10_eager_ms"] = timeit(loop, n=20)
                del g
            except Exception as e:  # noqa: BLE001
                res["check"]["loop_graph_error"] = repr(e)[:300]
        del pad, pkv
        torch.cuda.empty_cache()
s = res["step_ms"]
if s[1]["graph"] and s[10]["graph"]:
    b1, b10 = s[1]["graph"], s[10]["graph"]
    res["graph_derived"] = {"b10_over_b1": round(b10 / b1, 2), "sequential_10_from_steps_ms": round(10 * b1, 2),
                            **{f"onestep_picard_K{k}_ms": round(b1 + k * b10, 2) for k in (2, 3, 4, 6)}}
json.dump(res, open(OUT / "smolvla_graph.json", "w"), indent=1)
print(json.dumps(res, indent=1))
