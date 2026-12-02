"""GR00T N1.7 closed loop (lerobot_eval, e.g. LIBERO) with
  (1) frame-to-frame DELTA-quantized inputs of every linear on the per-inference path:
      Qwen3-VL vision blocks (qkv / proj / fc1 / fc2), patch mergers incl. deepstack mergers ("proj"),
      LLM layers 0-15 (qkv / o / gateup / down; GR00T keeps only the first 16 layers) and the action head's
      4-layer VL self-attention ("vlsa", runs once per inference on the VL features);
  (2) step-wise fake-quantized action-expert (DiT, 32 blocks) weights with a custom integration time list.
Delta datapath as closed_vlm_dq.py: X_hat = X_hat_prev + q * s, s = per-input-channel step of the 8-bit grid of both
frames, adaptive (max(s8, amax|d| / QMAX)) and rounded up to 2^k for d5p; first inference of an episode = 8-bit keyframe.
Qwen3-VL packs all cameras into one vision sequence (one call per inference), so prev is keyed by layer only.
GR00T time convention: t = 0 noise -> t = 1 actions; checkpoint default 4 Euler steps (0, .25, .5, .75 -> 1).
A3 Jump & Refine = --times 0,0.9,1 (Jump dt .9 from noise, Refine dt .1).
Expert weights: DiT transformer_blocks attn1.to_q/k/v, attn1.to_out.0, ff.net.0.proj, ff.net.2 (192 linears);
AdaLN norm1.linear, timestep / action encoders / decoder / proj_out stay bf16 (as pi0.5's adaRMS dense layers).
Weights are stored bf16 (inference runs under bf16 autocast anyway).
args (removed before lerobot_eval parses): --dq off|a8|d8|d4a|d5p  --times 0,0.25,0.5,0.75,1  --qsched spec,spec,...
  (one fp_formats spec per step, or a single spec for all steps)  --noise_seed N
"""

import atexit
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "quant_scripts"))
from fp_formats import quantize as fp_quantize  # noqa: E402

import lerobot.policies.groot.groot_n1_7 as gm  # noqa: E402
import lerobot.policies.groot.modeling_groot as mg  # noqa: E402
from lerobot.scripts import lerobot_eval  # noqa: E402


def _pop(name, default):
    if name in sys.argv:
        i = sys.argv.index(name)
        v = sys.argv[i + 1]
        del sys.argv[i:i + 2]
        return v
    return default


DQ = _pop("--dq", "off")
TIMES = [float(x) for x in _pop("--times", "0,0.25,0.5,0.75,1").split(",")]
SCHED = _pop("--qsched", "bf16").split(",")
if len(SCHED) == 1:
    SCHED = SCHED * (len(TIMES) - 1)
NOISE_SEED = int(_pop("--noise_seed", "0"))
# tb (token x 32-channel block mixed precision, vision + mergers; LLM + VL self-attn d5p):
#   per-channel pow2 step s = 2^round(log2(c * 2^TB_LOG2D)), c = robust per-channel amax of the episode keyframe
#   (clamp >= 0.1 median; static per episode, foldable into W); each (token, 32-ch block) uses the fewest bit-planes
#   that hold its max |q|: width in {0,2,3,4,5,6,8} (0 = block skipped), clipped at 8.  No camera information.
TB_LOG2D = float(_pop("--tb_log2d", "-3.5"))
assert len(SCHED) == len(TIMES) - 1, (SCHED, TIMES)
# cam4 / cam2: per-camera delta width in the vision encoder + mergers (tokens are packed front | wrist, equal halves;
#   front = first half, verified from data): fixed front camera 4-bit (|q| <= 7) / 2-bit (|q| <= 1), wrist camera 8-bit
#   (|q| <= 127); each camera gets its own per-channel pow2 adaptive step; LLM + VL self-attn stay d5p.
# v4p / v3p: uniform delta width over ALL vision + merger tokens (one shared per-channel pow2 step, |q| <= 7 / 3);
#   LLM + VL self-attn stay d5p (the uniform baseline for cam4 / token-level mixed precision).
assert DQ in ("off", "a8", "d8", "d4a", "d5p", "cam4", "cam2", "v4p", "v3p", "tb"), DQ
QMAX = {"a8": 127, "d8": 254, "d4a": 7, "d5p": 15, "cam4": 15, "cam2": 15, "v4p": 15, "v3p": 15, "tb": 15, "off": None}[DQ]
VQMAX = {"v4p": 7, "v3p": 3}.get(DQ)                    # vision / proj qmax
CAMQ = {"cam4": (7, 127), "cam2": (1, 127)}.get(DQ)     # (front, wrist) qmax for vision / proj
ADAPT = DQ in ("d4a", "d5p", "cam4", "cam2", "v4p", "v3p", "tb")
OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), ".")
print(f"[gdq] dq {DQ} qmax {QMAX} times {TIMES} qsched {SCHED} noise_seed {NOISE_SEED}", flush=True)

ST = {"c": {}, "active": False, "hooked": False, "prev": {}, "cur": {}, "key": True, "infer": 0, "episode": -1, "stats": {},
      "bank": None, "linears": None, "current": None}


def snap(s):
    return torch.exp2(torch.ceil(torch.log2(s))) if DQ in ("d5p", "cam4", "cam2", "v4p", "v3p", "tb") else s


def _acc(group, **kv):
    g = ST["stats"].setdefault(group, {})
    for k, v in kv.items():
        g[k] = g.get(k, 0.0) + float(v)


DUMP = os.environ.get("GDQ_DUMP")                      # path: raw bf16 X of selected layers, first GDQ_DUMP_N inferences
DUMP_N = int(os.environ.get("GDQ_DUMP_N", "8"))
DUMP_LAYERS = set(os.environ.get("GDQ_DUMP_LAYERS", ",".join(
    f"vis{i}.{p}" for i in (0, 4, 8, 12, 16, 20, 23) for p in ("qkv", "o", "fc1", "fc2"))).split(","))
DUMPED = []


def _quant(name, group, x):
    xf = x.float()
    shp = xf.shape
    X = xf.reshape(-1, shp[-1])
    if DUMP and name in DUMP_LAYERS and ST["infer"] < DUMP_N:
        DUMPED.append({"name": name, "infer": ST["infer"], "episode": ST["episode"], "X": X.bfloat16().cpu()})
    prev = ST["prev"].get(name)
    key = DQ == "a8" or ST["key"] or prev is None or prev.shape != X.shape
    if CAMQ is not None and group in ("vision", "proj"):
        h = X.shape[0] // 2
        xh = torch.cat([_core(X[:h], None if key else prev[:h], CAMQ[0], group + "_front", key),
                        _core(X[h:], None if key else prev[h:], CAMQ[1], group + "_wrist", key)])
    elif DQ == "tb" and group in ("vision", "proj") and X.shape[1] % 32 == 0:
        if key:
            c = X.abs().amax(0)
            ST["c"][name] = c.clamp_min(0.1 * c.median()).clamp_min(1e-8)
            xh = _core(X, None, QMAX, group, True)
        else:
            xh = _tb(X, prev, ST["c"][name], group)
    elif VQMAX is not None and group in ("vision", "proj"):
        xh = _core(X, prev, VQMAX, group, key)
    else:
        xh = _core(X, prev, QMAX, group, key)
    ST["cur"][name] = xh                                   # fp32 (massive activations overflow fp16)
    return xh.reshape(shp).to(x.dtype)


def _core(X, prev, qmax, group, key):
    if key:
        s = snap(X.abs().amax(0).clamp_min(1e-8) / 127.0)
        xh = torch.round(X / s).clamp(-127, 127) * s
    else:
        s8 = torch.maximum(X.abs().amax(0), prev.abs().amax(0)).clamp_min(1e-8) / 127.0
        d = X - prev
        s = snap(torch.maximum(s8, d.abs().amax(0) / qmax)) if ADAPT else s8
        q = torch.round(d / s)
        aq = q.abs()
        _acc(group, n=aq.numel(), z0=(aq == 0).sum(), z2=(aq <= 1).sum(), z4=(aq <= 7).sum(),
             z16=(aq <= 15).sum(), z8=(aq <= 127).sum(), clip=(aq > qmax).sum())
        _acc(group + "_d", d2=(d ** 2).sum(), x2=(X ** 2).sum())
        _acc(group + "_ch", nch=s.numel(), ratio=(s / s8).sum())
        xh = prev + q.clamp(-qmax, qmax) * s
    if not key or DQ == "a8":
        _acc(group + "_err", e2=((X - xh) ** 2).sum(), x2=(X ** 2).sum())
    return xh


TBW = [0, 2, 3, 4, 5, 6, 8]


def _tb(X, prev, c, group):
    d = X - prev
    s = torch.exp2(torch.round(torch.log2(c * 2.0 ** TB_LOG2D)))
    T, C = d.shape
    q = torch.round(d / s).reshape(T, C // 32, 32)
    m = q.abs().amax(-1, keepdim=True)
    b = torch.full_like(m, 8.0)
    for w in reversed(TBW[1:]):
        b = torch.where(m <= 2 ** (w - 1) - 1, torch.full_like(m, float(w)), b)
    b = torch.where(m == 0, torch.zeros_like(m), b)
    qmax = torch.exp2(b - 1) - 1
    qc = torch.where(b == 0, torch.zeros_like(q), torch.maximum(torch.minimum(q, qmax), -qmax)).reshape(T, C)
    xh = prev + qc * s
    g = group + "_tb"
    _acc(g, n=d.numel(), blocks=b.numel(), bits=(b * 32).sum(), clip=(q.abs() > qmax).sum(),
         **{f"w{w}": (b == w).sum() for w in TBW})
    h = T // 2                                             # packed front | wrist halves
    _acc(g + "_cam", nf=b[:h].numel(), nw=b[h:].numel(), bf=b[:h].sum(), bw=b[h:].sum())
    _acc(group + "_err", e2=((X - xh) ** 2).sum(), x2=(X ** 2).sum())
    _acc(group + "_d", d2=(d ** 2).sum(), x2=(X ** 2).sum())
    return xh


def _hook(name, group):
    def pre(mod, args):
        if not ST["active"]:
            return None
        x = args[0]
        c = ST["cur"].get("_in_" + name)
        if c is not None and c[0] is x:                    # shared input (q/k/v, gate/up)
            return (c[1],) + tuple(args[1:])
        xh = _quant(name, group, x)
        ST["cur"]["_in_" + name] = (x, xh)
        return (xh,) + tuple(args[1:])
    return pre


def install(model):
    qv = model.backbone.model.model
    for i, B in enumerate(qv.visual.blocks):
        B.attn.qkv.register_forward_pre_hook(_hook(f"vis{i}.qkv", "vision"))
        B.attn.proj.register_forward_pre_hook(_hook(f"vis{i}.o", "vision"))
        B.mlp.linear_fc1.register_forward_pre_hook(_hook(f"vis{i}.fc1", "vision"))
        B.mlp.linear_fc2.register_forward_pre_hook(_hook(f"vis{i}.fc2", "vision"))
    mergers = [("merger", qv.visual.merger)] + [(f"ds{j}", m) for j, m in enumerate(qv.visual.deepstack_merger_list)]
    for n, M in mergers:
        M.linear_fc1.register_forward_pre_hook(_hook(f"{n}.fc1", "proj"))
        M.linear_fc2.register_forward_pre_hook(_hook(f"{n}.fc2", "proj"))
    for i, L in enumerate(qv.language_model.layers):
        h = _hook(f"lm{i}.qkv", "vlm")
        for m in (L.self_attn.q_proj, L.self_attn.k_proj, L.self_attn.v_proj):
            m.register_forward_pre_hook(h)
        L.self_attn.o_proj.register_forward_pre_hook(_hook(f"lm{i}.o", "vlm"))
        h = _hook(f"lm{i}.gateup", "vlm")
        for m in (L.mlp.gate_proj, L.mlp.up_proj):
            m.register_forward_pre_hook(h)
        L.mlp.down_proj.register_forward_pre_hook(_hook(f"lm{i}.down", "vlm"))
    vs = model.action_head.vl_self_attention
    for i, B in enumerate(getattr(vs, "transformer_blocks", [])):
        h = _hook(f"vlsa{i}.qkv", "vlsa")
        for m in (B.attn1.to_q, B.attn1.to_k, B.attn1.to_v):
            m.register_forward_pre_hook(h)
        B.attn1.to_out[0].register_forward_pre_hook(_hook(f"vlsa{i}.o", "vlsa"))
        B.ff.net[0].proj.register_forward_pre_hook(_hook(f"vlsa{i}.fc1", "vlsa"))
        B.ff.net[2].register_forward_pre_hook(_hook(f"vlsa{i}.fc2", "vlsa"))
    ST["hooked"] = True
    print(f"[gdq] hooks: {len(qv.visual.blocks)} vision blocks, {len(mergers)} mergers, "
          f"{len(qv.language_model.layers)} LLM layers, {len(getattr(vs, 'transformer_blocks', []))} vlsa blocks",
          flush=True)


def setup_bank(model):
    names = ("attn1.to_q", "attn1.to_k", "attn1.to_v", "attn1.to_out.0", "ff.net.0.proj", "ff.net.2")
    lin = [m for n, m in model.action_head.model.transformer_blocks.named_modules()
           if any(n.endswith(s) for s in names) and isinstance(m, torch.nn.Linear)]
    bank = {}
    for k in sorted(set(SCHED)):
        bank[k] = [fp_quantize(m.weight.data.float(), k).bfloat16() for m in lin]
        err = sum((b.float() - m.weight.data.float()).norm() ** 2 for b, m in zip(bank[k], lin)) ** 0.5
        ref = sum(m.weight.data.float().norm() ** 2 for m in lin) ** 0.5
        print(f"[gdq] {k}: relative weight error {float(err / ref):.4f}", flush=True)
    ST.update(linears=lin, bank=bank)
    print(f"[gdq] {len(lin)} expert linears, {sum(m.weight.numel() for m in lin) / 1e6:.0f} M weights", flush=True)


def use(kind):
    if ST["current"] != kind:
        for m, w in zip(ST["linears"], ST["bank"][kind]):
            m.weight.data.copy_(w)
        ST["current"] = kind


def commit():
    if ST["active"]:
        ST["prev"] = {n: v for n, v in ST["cur"].items() if not n.startswith("_in_")}
        ST["cur"] = {}
        ST["key"] = False
        ST["infer"] += 1
        if DUMP and ST["infer"] == DUMP_N:              # save as soon as enough frames are in (run may be killed)
            torch.save(DUMPED, DUMP)
            print(f"[gdq] dumped {len(DUMPED)} records to {DUMP}", flush=True)
    ST["active"] = False


_orig_get_action = gm.GR00TN17.get_action


def get_action(self, inputs, options=None):
    """Arm the delta hooks for this inference's backbone + VL self-attention; denoising follows."""
    if DQ != "off" and not ST["hooked"]:
        install(self)
    if ST["bank"] is None:                                 # first inference: checkpoint weights are loaded by now
        setup_bank(self)
    ST["active"] = DQ != "off"
    ST["cur"] = {}
    if DUMP and ST["infer"] < DUMP_N:
        DUMPED.append({"name": "_inputs", "infer": ST["infer"], "episode": ST["episode"],
                       **{k: v.detach().cpu() for k, v in inputs.items()
                          if torch.is_tensor(v) and k in ("pixel_values", "image_grid_thw", "input_ids")}})
    return _orig_get_action(self, inputs, options)


@torch.no_grad()
def get_action_with_features(self, backbone_features, state_features, embodiment_id, backbone_output, action_input,
                             options=None):
    commit()                                               # backbone + vlsa done: commit this frame
    assert "action" not in action_input, "RTC path not supported"
    vl_embeds = backbone_features
    B, device = vl_embeds.shape[0], vl_embeds.device
    actions = torch.randn(size=(B, self.config.action_horizon, self.action_dim), dtype=vl_embeds.dtype,
                          device=device)
    for i, (t, tn) in enumerate(zip(TIMES[:-1], TIMES[1:])):
        use(SCHED[i])
        ts = torch.full(size=(B,), fill_value=int(t * self.num_timestep_buckets), device=device)
        af = self.action_encoder(actions, ts, embodiment_id)
        if self.config.add_pos_embed:
            pos = torch.arange(af.shape[1], dtype=torch.long, device=device)
            af = af + self.position_embedding(pos).unsqueeze(0)
        sa = torch.cat((state_features, af), dim=1)
        if self.config.use_alternate_vl_dit:
            out = self.model(hidden_states=sa, encoder_hidden_states=vl_embeds, timestep=ts,
                             image_mask=backbone_output.image_mask,
                             backbone_attention_mask=backbone_output.backbone_attention_mask)
        else:
            out = self.model(hidden_states=sa, encoder_hidden_states=vl_embeds, timestep=ts)
        pred = self.action_decoder(out, embodiment_id)
        actions = actions + (tn - t) * pred[:, -self.action_horizon:]
    return gm.BatchFeature(data={"action_pred": actions, "backbone_features": vl_embeds,
                                 "state_features": state_features})


_orig_reset = mg.GrootPolicy.reset


def reset(self):
    ST["prev"], ST["cur"], ST["key"] = {}, {}, True
    ST["episode"] += 1
    torch.manual_seed((NOISE_SEED * 1_000_003 + ST["episode"] * 7919) % 2**31)   # same noise per episode in all arms
    return _orig_reset(self)


gm.GR00TN17.get_action = get_action
gm.GR00TN17ActionHead.get_action_with_features = get_action_with_features
mg.GrootPolicy.reset = reset


@atexit.register
def dump():
    if DUMP and DUMPED:
        torch.save(DUMPED, DUMP)
        print(f"[gdq] dumped {len(DUMPED)} records to {DUMP}", flush=True)
    out = {"mode": DQ, "tb_log2d": TB_LOG2D if DQ == "tb" else None, "qmax": QMAX, "times": TIMES, "qsched": SCHED, "inferences": ST["infer"]}
    for g, v in ST["stats"].items():
        if g.endswith("_tb_cam"):
            out[g] = {"front_bits": v["bf"] / max(v["nf"], 1), "wrist_bits": v["bw"] / max(v["nw"], 1)}
        elif g.endswith("_tb"):
            out[g] = {"avg_bits": v["bits"] / max(v["n"], 1), "clip": v["clip"] / max(v["n"], 1),
                      **{f"w{w}": v[f"w{w}"] / max(v["blocks"], 1) for w in TBW}}
        elif g.endswith("_ch"):
            out[g] = {"mean_step_over_s8": v["ratio"] / max(v["nch"], 1)}
        elif g.endswith("_err"):
            out[g] = {"rel_err": (v["e2"] / max(v["x2"], 1e-30)) ** 0.5}
        elif g.endswith("_d"):
            out[g] = {"rel_delta": (v["d2"] / max(v["x2"], 1e-30)) ** 0.5}
        else:
            n = max(v["n"], 1)
            o = out[g] = {k: v[k] / n for k in ("z0", "z2", "z4", "z16", "z8", "clip")}
            o["bitcost_tiered_rel8"] = ((o["z2"] - o["z0"]) * 2 + (o["z4"] - o["z2"]) * 4 + (o["z16"] - o["z4"]) * 5
                                        + (o["z8"] - o["z16"]) * 8 + (1 - o["z8"]) * 9) / 8
    os.makedirs(OUTDIR, exist_ok=True)
    json.dump(out, open(os.path.join(OUTDIR, "vlm_dq_stats.json"), "w"), indent=1)
    print(f"[gdq] {json.dumps(out)}", flush=True)


if __name__ == "__main__":
    lerobot_eval.main()
