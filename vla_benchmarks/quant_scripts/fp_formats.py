"""Weight-only 4-bit fake quantizers for the FP-vs-integer/BCQ comparison (returns the dequantized fp32 weight).

Spec strings (used by vlabench_fmt_shadow.py):
  bf16                      identity
  int4_<G>                  int4 shift grid (midrange c, 16 levels over [min, max]) == rbcq r=2; G = c (per output
                            channel) or g<n> (groups of n consecutive input weights)
  rbcq<r>_<G>               range-anchored BCQ, 4 planes (rbcq.py)
  fp4_<G>                   FP4 E2M1 (levels 0, .5, 1, 1.5, 2, 3, 4, 6), fp32 scale = absmax / 6
  mxfp4                     OCP MX: groups of 32, E8M0 (power-of-two) scale 2^(floor(log2 absmax) - 2), saturate at 6
  nvfp4                     groups of 16, E4M3 block scale (absmax / 6 / global) x fp32 per-tensor global scale
  nf4_<G>                   NormalFloat4 (bitsandbytes table), absmax scale
  <spec>+keep<p>            the p% largest |w| of the matrix are kept exact; the rest is quantized with those entries
                            set to 0 (so they no longer stretch the range), e.g. rbcq1.75_c+keep1
  <spec>@<bits>             rbcq only: use the first <bits> planes (nested), e.g. rbcq1.75_c@2
"""

import re

import torch

from rbcq import rbcq

E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236023, 1.0])


def _nearest(x, levels):
    """Round x to the nearest value of the sorted 1-D tensor levels (values beyond the ends saturate)."""
    lv = levels.to(x.device, x.dtype)
    mid = (lv[1:] + lv[:-1]) / 2
    return lv[torch.bucketize(x, mid)]


def e2m1(x):
    return torch.sign(x) * _nearest(x.abs(), E2M1)


def _groups(w, G):
    """(rows, cols) -> (n_groups, group_len) view and the group length; G = 'c' or 'g<n>'."""
    g = w.shape[1] if G == "c" else int(G[1:])
    assert w.shape[1] % g == 0, (w.shape, g)
    return w.reshape(-1, g)


def fp4(w, G):
    wg = _groups(w, G)
    s = (wg.abs().amax(-1, keepdim=True) / 6).clamp_min(1e-12)
    return (e2m1(wg / s) * s).reshape(w.shape)


def mxfp4(w):
    wg = _groups(w, "g32")
    amax = wg.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    s = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    return (e2m1(wg / s) * s).reshape(w.shape)


def nvfp4(w):
    wg = _groups(w, "g16")
    gs = (w.abs().amax() / (6 * 448)).clamp_min(1e-30)
    s = (wg.abs().amax(-1, keepdim=True) / 6 / gs).to(torch.float8_e4m3fn).float().clamp_min(2 ** -9) * gs
    return (e2m1(wg / s) * s).reshape(w.shape)


def nf4(w, G):
    wg = _groups(w, G)
    s = wg.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    return (_nearest(wg / s, NF4) * s).reshape(w.shape)


def quantize(w, spec):
    w = w.float()
    m = re.fullmatch(r"(.+)\+keep([\d.]+)", spec)
    if m:
        k = max(1, int(round(w.numel() * float(m.group(2)) / 100)))
        thr = w.abs().flatten().kthvalue(w.numel() - k).values
        mask = w.abs() > thr
        return torch.where(mask, w, quantize(torch.where(mask, torch.zeros_like(w), w), m.group(1)))
    if spec == "bf16":
        return w
    if spec == "mxfp4":
        return mxfp4(w)
    if spec == "nvfp4":
        return nvfp4(w)
    m = re.fullmatch(r"(int4|fp4|nf4|rbcq[\d.]+)_(c|g\d+)(?:@(\d))?", spec)
    assert m, spec
    kind, G, bits = m.group(1), m.group(2), int(m.group(3) or 4)
    if kind == "fp4":
        return fp4(w, G)
    if kind == "nf4":
        return nf4(w, G)
    r = 2.0 if kind == "int4" else float(kind[4:])
    return rbcq(w, r, 0 if G == "c" else int(G[1:]))[bits]


if __name__ == "__main__":                                   # self-check on a heavy-tailed random matrix
    torch.manual_seed(0)
    w = torch.randn(512, 1024) * 0.02
    w[:, ::97] *= 8                                          # outlier input columns, as in the pi0.5 expert
    x = torch.randn(1024, 64)
    for sp in ("bf16", "int4_c", "rbcq2_c", "rbcq1.75_c", "rbcq1.75_c+keep1", "fp4_c", "int4_g32", "fp4_g32",
               "mxfp4", "int4_g16", "nvfp4", "nf4_g64", "int4_g64", "rbcq1.75_c@2"):
        q = quantize(w, sp)
        lv = q[0].unique().numel()
        print(f"{sp:18s} weight rel err {float((q - w).norm() / w.norm()):.4f}   "
              f"output rel err {float(((q - w) @ x).norm() / (w @ x).norm()):.4f}   distinct levels row0 {lv}")
    assert torch.equal(quantize(w, "int4_c"), quantize(w, "rbcq2_c"))
