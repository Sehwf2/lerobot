"""RoboCasa closed loop: frame-to-frame DELTA-quantized compute in the vision encoder + projector + VLM (prefix path),
on top of the A3 Jump & Refine 2-step action expert (closed_a3_quant.py; expert bf16 unless --qsched is given).

For every linear layer of the prefix path (SigLIP q/k/v/out/fc1/fc2, projector, Gemma q/k/v/o/gate/up/down; q/k/v and
gate/up share one input) the input X of the current inference is replaced by a reconstruction X_hat that the delta
datapath would actually compute with:
  s      = per input channel 8-bit grid step of the CURRENT frame, amax_tokens |X| / 127 (foldable into W)
  q      = round((X - X_hat_prev) / s), clipped to +-QMAX
  X_hat  = X_hat_prev + q * s           -> layer output = W X_hat = Y_prev + W (q s)   (exactly the delta datapath)
X_hat_prev is the previous INFERENCE's reconstruction (one inference per executed chunk, i.e. ~50 env steps apart).
Because X_hat is tracked (not X), clipping error is not lost: it is carried into the next frame's delta.
The first inference of an episode is a keyframe: X_hat = 8-bit per-channel quant of X.
Nonlinear ops (norms, softmax, GELU, residual adds) use the full values, as a real design must keep them dense.
Modes (--dq):
  a8    dense 8-bit per-channel activation quant every inference (no delta; reference datapath)
  d8    delta on the 8-bit grid, |q| <= 127 (lossless w.r.t. a8 accuracy; cost = tiered 0/2/4/8-bit by |q|)
  d4    delta capped at 4 bits (|q| <= 7), excess carried to later frames
  d2    delta capped at 2 bits (|q| <= 1)
  off   no change (bf16)
Stats per layer group (vision / proj / vlm) over all non-keyframe inferences: fraction of q == 0, |q| <= 1, <= 7,
clipped, and rel error ||X - X_hat|| / ||X||; written to <output_dir>/vlm_dq_stats.json.
usage: as closed_a3_quant.py plus --dq <mode>.
"""

import atexit
import json
import os
import sys

import torch

DQ = "off"
if "--dq" in sys.argv:
    i = sys.argv.index("--dq")
    DQ = sys.argv[i + 1]
    del sys.argv[i:i + 2]
# a8 dense 8-bit | d8 lossless delta on the 8-bit grid (|q| <= 254, 9-bit escape) | d4g / d2g delta on the 8-bit grid
# saturated at 4 / 2 bits (excess carried to later frames) | d4a / d2a 4 / 2-bit delta with an adaptive per-channel
# step s = max(s8, amax_tokens|delta| / qmax) (never saturates; coarser step when the frame changed a lot)
# d4p / d4c: d4a with the step restricted to a multiply-free form (also on the keyframe):
#   d4p  s = 2^ceil(log2 s)                       (pure power of two -> q*s is a shift)
#   d4c  s = c_i * 2^ceil(log2(s / c_i))          (c_i: static per-channel scale folded into W, calibrated once from
#        the first keyframe the process sees for that layer; per-frame part is only the shift exponent)
#   d5p  s = 2^ceil(log2 s) with a 5-bit delta (|q| <= 15): pow2 step but never coarser than d4a's
#   d4h  s rounded up to {1, 1.5} * 2^k (half-octave; q*s = (q<<k) + (q<<(k-1)), one shift-add)
assert DQ in ("off", "a8", "d8", "d4g", "d2g", "d4a", "d2a", "d4p", "d4c", "d5p", "d4h"), DQ
QMAX = {"a8": 127, "d8": 254, "d4g": 7, "d2g": 1, "d4a": 7, "d2a": 1, "d4p": 7, "d4c": 7, "d5p": 15, "d4h": 7,
        "off": None}[DQ]
ADAPT = DQ in ("d4a", "d2a", "d4p", "d4c", "d5p", "d4h")
CAL = {}                                               # d4c static per-channel scale, keyed by layer (shared across cameras)


def snap(s, name):
    """Round the step UP to the hardware-representable form (never smaller -> no new clipping)."""
    if DQ in ("d4p", "d5p"):
        return torch.exp2(torch.ceil(torch.log2(s)))
    if DQ == "d4h":
        p = torch.exp2(torch.floor(torch.log2(s)))
        return torch.where(s <= p, p, torch.where(s <= 1.5 * p, 1.5 * p, 2 * p))
    if DQ == "d4c":
        c = CAL.setdefault(name.split("#")[0], s.clone())
        return c * torch.exp2(torch.ceil(torch.log2(s / c) - 1e-6))
    return s

# VDQ_BASE: a3 (RoboCasa A3 2-step expert + reorder, closed_a3_quant.py) | plain (any lerobot_eval env, checkpoint's own
# 10-step bf16 expert, noise reseeded per episode) | vlabench (actioncache/vlabench_eval.py driver, base 10-step)
BASE = os.environ.get("VDQ_BASE", "a3")
assert BASE in ("a3", "plain", "vlabench"), BASE
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
if BASE == "a3":
    import closed_a3_quant as A  # noqa: E402  (patches euler / reset / pre-post processors)
import lerobot.policies.pi05.modeling_pi05 as mp  # noqa: E402

OUTDIR = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), None)
if OUTDIR is None:
    OUTDIR = next((sys.argv[j + 1] for j, a in enumerate(sys.argv) if a == "--out"), ".")
NOISE_SEED = int(os.environ.get("VDQ_NOISE_SEED", "0"))
ST = {"active": False, "hooked": False, "prev": {}, "cur": {}, "key": True, "infer": 0, "episode": -1,
      "stats": {}, "img_valid": None, "tok_valid": None}
print(f"[vdq] mode {DQ} qmax {QMAX}", flush=True)


def _acc(group, **kv):
    g = ST["stats"].setdefault(group, {})
    for k, v in kv.items():
        g[k] = g.get(k, 0.0) + float(v)


CHECK = os.environ.get("VDQ_CHECK") == "1"
DUMP = os.environ.get("VDQ_DUMP")                      # debug: path; raw X / X_hat_prev for a few layers, inferences 0-3
DUMP_LAYERS = set(os.environ.get("VDQ_DUMP_LAYERS", "vis0.qkv,vis13.fc1,vis13.fc2,vis26.fc2,proj,lm0.qkv,lm9.gateup,"
                                                     "lm9.down,lm16.down").split(","))
DUMP_N = int(os.environ.get("VDQ_DUMP_N", "4"))         # inferences dumped (raw X in bf16 = exact model values)
DUMPED = []


def _counted(name, group):
    """Stats only for computation a real design would do: skip masked (empty) cameras in vision / projector."""
    if group in ("vision", "proj") and ST["img_valid"] is not None:
        k = int(name.split("#")[1])
        return k < len(ST["img_valid"]) and ST["img_valid"][k]
    return True


def _quant(name, group, x):
    """x: (..., C) input of a linear. Returns the reconstruction the datapath computes with."""
    xf = x.float()
    shp = xf.shape
    X = xf.reshape(-1, shp[-1])
    prev = ST["prev"].get(name)
    base = name.split("#")[0]
    if DUMP and base in DUMP_LAYERS and ST["infer"] < DUMP_N:
        DUMPED.append({"name": name, "infer": ST["infer"], "episode": ST["episode"], "X": X.bfloat16().cpu(),
                       "prev": None if prev is None else prev.half().cpu(), "nvalid": ST.get("nvalid")})
    if DQ == "a8" or ST["key"] or prev is None or prev.shape != X.shape:
        s = snap(X.abs().amax(0).clamp_min(1e-8) / 127.0, name)
        xh = torch.round(X / s).clamp(-127, 127) * s
    else:
        prev = prev.float()
        s8 = torch.maximum(X.abs().amax(0), prev.abs().amax(0)).clamp_min(1e-8) / 127.0   # 8-bit grid of both frames
        d = X - prev
        s = snap(torch.maximum(s8, d.abs().amax(0) / QMAX), name) if ADAPT else s8
        q = torch.round(d / s)
        if _counted(name, group):
            aq, dd, xx = q.abs(), d, X
            if group == "vlm" and ST["tok_valid"] is not None:   # real tokens only (padding / empty cameras skipped)
                v = ST["tok_valid"]
                sel = lambda t: t.reshape(-1, v.numel(), t.shape[-1])[:, v]
                aq, dd, xx = sel(aq), sel(d), sel(X)
            _acc(group, n=aq.numel(), z0=(aq == 0).sum(), z2=(aq <= 1).sum(), z4=(aq <= 7).sum(),
                 z16=(aq <= 15).sum(), z8=(aq <= 127).sum(), clip=(aq > QMAX).sum())
            _acc(group + "_d", d2=(dd ** 2).sum(), x2=(xx ** 2).sum())
            _acc(group + "_ch", nch=s.numel(), coarse=(s > s8).sum(), ratio=(s / s8).sum())
        q = q.clamp(-QMAX, QMAX)
        xh = prev + q * s
    if (not ST["key"] or DQ == "a8") and _counted(name, group):
        _acc(group + "_err", e2=((X - xh) ** 2).sum(), x2=(X ** 2).sum())
    if CHECK and not (torch.isfinite(xh).all() and torch.isfinite(X).all()):
        bad = ~torch.isfinite(xh)
        print(f"[vdq-check] infer {ST['infer']} key {ST['key']} {name}: nonfinite xh {int(bad.sum())} "
              f"X absmax {float(X.abs().max()):.4g} finite(X) {bool(torch.isfinite(X).all())} "
              f"prev absmax {float(prev.abs().max()) if prev is not None else -1:.4g}", flush=True)
    ST["cur"][name] = xh                                 # stored reconstruction in fp32 (fp16 overflowed: Gemma
                                                         # lm17.down inputs reach 1.3e5 > 65504 -> inf -> NaN)
    return xh.reshape(shp).to(x.dtype)


def _hook(name, group):
    """One hook per weight-sharing input group; the vision tower runs once PER CAMERA, so the stored reconstruction is
    keyed by (layer, call index within this inference)."""
    def pre(mod, args):
        if not ST["active"]:
            return None
        x = args[0]
        c = ST["cur"].get("_in_" + name)
        if c is not None and c[0] is x:                  # shared input (q/k/v, gate/up): reuse
            return (c[1],) + tuple(args[1:])
        k = ST["calls"].get(name, 0)
        ST["calls"][name] = k + 1
        xh = _quant(f"{name}#{k}", group, x)
        ST["cur"]["_in_" + name] = (x, xh)
        return (xh,) + tuple(args[1:])
    return pre


def install(model):
    pg = model.paligemma_with_expert.paligemma
    for i, L in enumerate(pg.model.vision_tower.vision_model.encoder.layers):
        h = _hook(f"vis{i}.qkv", "vision")
        for m in (L.self_attn.q_proj, L.self_attn.k_proj, L.self_attn.v_proj):
            m.register_forward_pre_hook(h)
        L.self_attn.out_proj.register_forward_pre_hook(_hook(f"vis{i}.o", "vision"))
        L.mlp.fc1.register_forward_pre_hook(_hook(f"vis{i}.fc1", "vision"))
        L.mlp.fc2.register_forward_pre_hook(_hook(f"vis{i}.fc2", "vision"))
    pg.model.multi_modal_projector.linear.register_forward_pre_hook(_hook("proj", "proj"))
    for i, L in enumerate(pg.model.language_model.layers):
        h = _hook(f"lm{i}.qkv", "vlm")
        for m in (L.self_attn.q_proj, L.self_attn.k_proj, L.self_attn.v_proj):
            m.register_forward_pre_hook(h)
        L.self_attn.o_proj.register_forward_pre_hook(_hook(f"lm{i}.o", "vlm"))
        h = _hook(f"lm{i}.gateup", "vlm")
        for m in (L.mlp.gate_proj, L.mlp.up_proj):
            m.register_forward_pre_hook(h)
        L.mlp.down_proj.register_forward_pre_hook(_hook(f"lm{i}.down", "vlm"))
    ST["hooked"] = True


_orig_embed = mp.PI05Pytorch.embed_prefix


def embed_prefix(self, images, img_masks, tokens, masks, *a, **k):
    """Start of an inference's prefix (vision + projector + VLM): arm the hooks; the prefix forward follows."""
    if DQ != "off" and not ST["hooked"]:
        install(self)
    ST["active"] = DQ != "off"
    ST["cur"], ST["calls"] = {}, {}
    ST["img_valid"] = [bool(m.reshape(-1)[-1]) for m in img_masks]          # batch size 1
    out = _orig_embed(self, images, img_masks, tokens, masks, *a, **k)
    ST["tok_valid"] = out[1][0].bool()                                        # prefix pad mask (B=1)
    if DUMP and ST["infer"] < DUMP_N:
        DUMPED.append({"name": "_pixels", "infer": ST["infer"], "episode": ST["episode"],
                       "images": [im.reshape(-1, *im.shape[-3:])[-1].bfloat16().cpu() for im in images],
                       "img_valid": ST["img_valid"], "tok_valid": ST["tok_valid"].cpu(), "tokens": tokens[0].cpu()})
    return out


def commit():
    if ST["active"]:                                     # prefix (vision + VLM) is done: commit this frame
        ST["prev"] = {n: v for n, v in ST["cur"].items() if not n.startswith("_in_")}
        ST["cur"] = {}
        ST["key"] = False
        ST["infer"] += 1
    ST["active"] = False


def new_episode():
    ST["prev"], ST["cur"], ST["key"] = {}, {}, True     # next inference is a keyframe
    ST["episode"] += 1


mp.PI05Pytorch.embed_prefix = embed_prefix
if BASE in ("a3", "plain"):
    _euler = mp.euler_integrate                          # closed_a3_quant's schedule (a3) or the original (plain)

    def euler(*a, **k):
        commit()
        return _euler(*a, **k)

    mp.euler_integrate = euler
    _reset = mp.PI05Policy.reset

    def reset(self, *a, **k):
        new_episode()
        if BASE == "plain":                              # same noise per episode for every arm (paired runs)
            torch.manual_seed((NOISE_SEED * 1_000_003 + ST["episode"] * 7919) % 2**31)
        return _reset(self, *a, **k)

    mp.PI05Policy.reset = reset
else:
    import zlib
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "actioncache"))
    import actioncache  # noqa: E402
    _orig_euler_ac = actioncache.CachedPI05Sampler._euler
    _orig_predict = actioncache.CachedPI05Sampler.predict_chunk

    def _euler_ac(self, *a, **k):
        commit()
        return _orig_euler_ac(self, *a, **k)

    def predict_chunk(self, batch, noise=None):
        g = sys.modules["__main__"].__dict__
        if len(g["agent"].log) == 0:                     # first inference of an episode (as vlabench_quant.py)
            new_episode()
            rec = g["rec"]
            torch.manual_seed((NOISE_SEED * 1_000_003 + rec["seed"] * 101 + zlib.crc32(rec["task"].encode())) % 2**31)
        return _orig_predict(self, batch, noise)

    actioncache.CachedPI05Sampler._euler = _euler_ac
    actioncache.CachedPI05Sampler.predict_chunk = predict_chunk


@atexit.register
def dump():
    if DUMP and DUMPED:
        torch.save(DUMPED, DUMP)
        print(f"[vdq] dumped {len(DUMPED)} tensors to {DUMP}", flush=True)
    out = {"mode": DQ, "qmax": QMAX, "inferences": ST["infer"]}
    for g, v in ST["stats"].items():
        if g.endswith("_ch"):
            out[g] = {"coarser_than_8bit_frac": v["coarse"] / max(v["nch"], 1), "mean_step_over_s8": v["ratio"] / max(v["nch"], 1)}
        elif g.endswith("_err"):
            out[g] = {"rel_err": (v["e2"] / max(v["x2"], 1e-30)) ** 0.5}
        elif g.endswith("_d"):
            out[g] = {"rel_delta": (v["d2"] / max(v["x2"], 1e-30)) ** 0.5}
        else:
            n = max(v["n"], 1)
            out[g] = {k: v[k] / n for k in ("z0", "z2", "z4", "z16", "z8", "clip")}
            o = out[g]                                   # variable-length code: 0 / 2 / 4 / 5 / 8 / 9 bits by |q|
            o["bitcost_tiered_rel8"] = ((o["z2"] - o["z0"]) * 2 + (o["z4"] - o["z2"]) * 4 + (o["z16"] - o["z4"]) * 5
                                        + (o["z8"] - o["z16"]) * 8 + (1 - o["z8"]) * 9) / 8
    json.dump(out, open(os.path.join(OUTDIR, "vlm_dq_stats.json"), "w"), indent=1)
    print(f"[vdq] {json.dumps(out)}", flush=True)


if __name__ == "__main__":
    if BASE == "a3":
        A.lerobot_eval.main()
    elif BASE == "plain":
        from lerobot.scripts import lerobot_eval
        lerobot_eval.main()
    else:
        import runpy
        sys.argv[0] = os.path.join(os.path.dirname(HERE), "actioncache", "vlabench_eval.py")
        runpy.run_path(sys.argv[0], run_name="__main__")
