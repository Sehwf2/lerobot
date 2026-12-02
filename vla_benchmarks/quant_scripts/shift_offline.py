"""Offline weight error of TASQ-style bit-shift precision (int4 storage -> int3/int2 by right shift) on pi0.5 expert.

TASQ (arXiv 2608.03057) Eq. 11-12: alpha = (max - min) / 2^n, z = -min / alpha, Q_n = clamp(floor(w / alpha + z), 0, 2^n - 1).
Lower precision m: Q_m = Q_n >> (n - m), with the same stored (alpha, z). Dequant variants compared:
  literal  Eq. 13 as printed with the m-bit grid: 2^m/(2^m-1) * alpha_m * (Q_m - z_m)
  stretch  codes span [min, max]:                 min + Q_m * (max - min) / (2^m - 1)
  mid      bin midpoint (shift + const offset):   min + (Q_m + 0.5) * (max - min) / 2^m
Reference: direct asymmetric RTN at m bits (eval_quant._asym).
"""

import sys

import torch
from safetensors import safe_open

PATH = "./vla_models/pi05_libero_finetuned/model.safetensors"
TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


def groups(w, g):
    return w.reshape(-1, g) if g else w


def shift_q(w, n, m, mode, g):
    shp, wg = w.shape, groups(w, g)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    rng = (hi - lo).clamp_min(1e-12)
    a = rng / 2**n
    qn = torch.clamp(torch.floor((wg - lo) / a), 0, 2**n - 1)
    qm = torch.floor(qn / 2 ** (n - m))
    if mode == "literal":
        am = a * 2 ** (n - m)
        r = 2**m / (2**m - 1) * am * (qm + lo / am)
    elif mode == "stretch":
        r = lo + qm * rng / (2**m - 1)
    else:
        r = lo + (qm + 0.5) * rng / 2**m
    return r.reshape(shp)


def asym(w, q, g):
    shp, wg = w.shape, groups(w, g)
    lo, hi = wg.amin(-1, keepdim=True), wg.amax(-1, keepdim=True)
    s = ((hi - lo) / (2**q - 1)).clamp_min(1e-12)
    return (torch.clamp(torch.round((wg - lo) / s), 0, 2**q - 1) * s + lo).reshape(shp)


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    f = safe_open(PATH, "pt")
    ws = [f.get_tensor(k).to(dev).float() for k in f.keys()
          if "gemma_expert.model.layers." in k and k.split(".")[-2] in TARGETS]
    print(f"{len(ws)} linears")
    norm = sum((w**2).sum().item() for w in ws)
    for g in (0, 256, 128):
        gname = "channel" if g == 0 else f"g{g}"
        for m in (4, 3, 2):
            row = {"direct_asym": sum(((asym(w, m, g) - w) ** 2).sum().item() for w in ws) / norm}
            for mode in ("literal", "stretch", "mid"):
                row[mode] = sum(((shift_q(w, 4, m, mode, g) - w) ** 2).sum().item() for w in ws) / norm
            print(f"{gname:8s} int{m}  " + "  ".join(f"{k}={v:.2e}" for k, v in row.items()))
