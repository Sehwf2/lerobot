"""Nested ("store once, run at 4/3/2 bits") BCQ variants vs TASQ-style int4 shift, on pi0.5 expert weights.

Each method builds one 4-plane/4-bit representation; 3- and 2-bit operating weights drop the trailing planes/LSBs.
  shift     int4 floor storage, right shift, mid dequant (shift_offline.shift_q)
  greedy    greedy BCQ, 4 planes; truncation == greedy BCQ at that width
  alt4      alternating BCQ fitted at 4 planes, planes sorted by |alpha|, then truncated
  prog      alternating BCQ fitted at 2 planes, planes 3-4 added greedily on the residual
  direct    alternating BCQ fitted separately at each width (not nested; reference only)
No zero point / bias in any BCQ variant. Groups along the input dim; g=0 means per output channel.
"""

import itertools
import sys

import torch
from safetensors import safe_open

from shift_offline import PATH, TARGETS, shift_q

WIDTHS = (4, 3, 2)


def _greedy(r, q):
    B, A = [], []
    for _ in range(q):
        b = torch.where(r >= 0, 1.0, -1.0)
        a = r.abs().mean(-1, keepdim=True)
        B.append(b), A.append(a)
        r = r - a * b
    return torch.stack(B, -1), torch.cat(A, -1)  # [G, g, q], [G, q]


def _alt(w, q, iters=15):
    B, A = _greedy(w, q)
    combos = torch.tensor(list(itertools.product([-1.0, 1.0], repeat=q)), device=w.device)
    for _ in range(iters):
        XtX = B.transpose(1, 2) @ B + 1e-6 * torch.eye(q, device=w.device)
        A = torch.linalg.solve(XtX, B.transpose(1, 2) @ w[..., None])[..., 0]
        idx = (w[..., None] - (combos @ A.T).T[:, None, :]).abs().argmin(-1)
        B = combos[idx]
    order = A.abs().argsort(-1, descending=True)  # MSB-like plane first
    A = A.gather(-1, order)
    B = B.gather(-1, order[:, None, :].expand_as(B))
    sign = torch.sign(A).clamp_min(0) * 2 - 1  # keep alphas positive
    return B * sign[:, None, :], A * sign


def _recon(B, A, m):
    return (B[..., :m] * A[:, None, :m]).sum(-1)


def nested(w, method, g):
    """Returns {width: reconstruction} for one weight matrix."""
    shp = w.shape
    wg = w.reshape(-1, g or shp[1])
    if method == "shift":
        return {m: shift_q(w, 4, m, "mid", g) for m in WIDTHS}
    if method == "direct":
        return {m: _recon(*_alt(wg, m), m).reshape(shp) for m in WIDTHS}
    if method == "greedy":
        B, A = _greedy(wg, 4)
    elif method == "alt4":
        B, A = _alt(wg, 4)
    elif method == "prog":
        B2, A2 = _alt(wg, 2)
        B34, A34 = _greedy(wg - _recon(B2, A2, 2), 2)
        B, A = torch.cat([B2, B34], -1), torch.cat([A2, A34], -1)
    return {m: _recon(B, A, m).reshape(shp) for m in WIDTHS}


if __name__ == "__main__":
    dev = sys.argv[1] if len(sys.argv) > 1 else "cuda"
    f = safe_open(PATH, "pt")
    keys = [k for k in f.keys() if "gemma_expert.model.layers." in k and k.split(".")[-2] in TARGETS]
    norm = sum((f.get_tensor(k).float() ** 2).sum().item() for k in keys)
    for g in (0, 256):
        print(f"--- {'channel' if g == 0 else f'g{g}'}  (relative weight MSE, lower is better)")
        for method in ("shift", "greedy", "alt4", "prog", "direct"):
            err = dict.fromkeys(WIDTHS, 0.0)
            for k in keys:
                w = f.get_tensor(k).to(dev).float()
                for m, r in nested(w, method, g).items():
                    err[m] += ((r - w) ** 2).sum().item()
            print(f"{method:7s} " + "  ".join(f"{m}bit={err[m] / norm:.3f}" for m in WIDTHS), flush=True)
