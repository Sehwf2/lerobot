"""Summarize vlm_delta_robocasa.py runs.
usage: vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/vlm_delta_analyze.py <dir> [<dir> ...]
(each dir holds vlm_delta.npz; parts are concatenated). Prints, per gap (env steps between frames) and per layer group
(vision qkv/o/fc1/fc2, projector, VLM image-token and text-token qkv/o/gateup/down), the mean over frames and layers of
rel ||dX||/||X|| and the element / token fractions whose 8-bit-grid delta is 0 / fits 2-bit / fits 4-bit, plus a
MAC-weighted summary (each linear weighted by its MACs) of an ideal "zero-skip + 2/4/8-bit tier" delta datapath:
  effective bit-MAC cost relative to dense 8-bit = sum_w [ (z2 - z0) * 2 + (z4 - z2) * 4 + (1 - z4) * 8 ] / 8
and the token-skip-only saving (tokens whose delta is all zero). Writes <first dir>/../vlm_delta_summary.json and a
figure vlm_delta_layers.png (per-layer z0 / z4 for each gap).
"""

import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

DIRS = sys.argv[1:]
Z = [np.load(os.path.join(d, "vlm_delta.npz")) for d in DIRS]
names = list(Z[0]["names"])
gaps = list(Z[0]["gaps"])
MET = ("rel", "z0", "z2", "z4", "t0", "t2", "t4")


def cat(key):
    return np.concatenate([z[key] for z in Z if key in z])


n_frames = sum(len(z["step"]) for z in Z)
n_eps = sum(len(set(z["episode"])) for z in Z)
print(f"{n_frames} shadow frames, {n_eps} episodes, dirs {DIRS}")

# MACs per token per linear (input dim x output dim x number of linears sharing that input)
VIS = {"qkv": 1152 * 1152 * 3, "o": 1152 * 1152, "fc1": 1152 * 4304, "fc2": 4304 * 1152}
LM = {"qkv": 2048 * (2048 + 256 + 256), "o": 2048 * 2048, "gateup": 2048 * 16384 * 2, "down": 16384 * 2048}


def group(n):
    if n.startswith("vis"):
        return "vis." + n.split(".")[1]
    if n == "proj":
        return "proj"
    if n.startswith("lm"):
        sub, reg = re.match(r"lm\d+\.(\w+)@(\w+)", n).groups()
        return f"lm_{reg}.{sub}"
    return n


def macs(n, ntok_txt=60):
    if n.startswith("vis"):
        return VIS[n.split(".")[1]] * 768
    if n == "proj":
        return 1152 * 2048 * 768
    if n.startswith("lm"):
        sub, reg = re.match(r"lm\d+\.(\w+)@(\w+)", n).groups()
        return LM[sub] * (768 if reg == "img" else ntok_txt)
    return 0


lin = [i for i, n in enumerate(names) if not n.startswith("pix")]
pix = [i for i, n in enumerate(names) if n.startswith("pix")]
groups = sorted({group(names[i]) for i in lin}, key=lambda g: (not g.startswith("vis"), g != "proj", g))
out = {"n_frames": int(n_frames), "n_episodes": int(n_eps), "gaps": {}}
for g in gaps:
    M = {m: cat(f"{m}_g{g}") for m in MET if any(f"{m}_g{g}" in z for z in Z)}
    if not M:
        continue
    nf = int((~np.isnan(M["rel"][:, lin[0]])).sum())
    r = {"n_frames": nf, "pixels": {}, "groups": {}}
    r["pixels"]["mad"] = round(float(np.nanmean(cat(f"mad_g{g}")[:, pix])), 3)
    r["pixels"]["patch_le2"] = round(float(np.nanmean(cat(f"patch_le2_g{g}")[:, pix])), 4)
    print(f"\n=== gap {g} env steps ({nf} frame pairs)  pixels: mean|d|={r['pixels']['mad']}  "
          f"patches with max|d|<=2: {r['pixels']['patch_le2']:.3f}")
    print(f"  {'group':18s}" + "".join(f"{m:>8s}" for m in MET))
    for gr in groups:
        idx = [i for i in lin if group(names[i]) == gr]
        v = {m: float(np.nanmean(M[m][:, idx])) for m in MET}
        r["groups"][gr] = {m: round(x, 4) for m, x in v.items()}
        print(f"  {gr:18s}" + "".join(f"{v[m]:8.3f}" for m in MET))
    for part, sel in (("vision+proj", lambda n: n.startswith("vis") or n == "proj"), ("vlm", lambda n: n.startswith("lm")),
                      ("all", lambda n: True)):
        idx = [i for i in lin if sel(names[i])]
        w = np.array([macs(names[i]) for i in idx], float)
        w /= w.sum()
        z0, z2, z4, t0 = (np.nanmean(M[m][:, idx], 0) for m in ("z0", "z2", "z4", "t0"))
        cost = float(np.sum(w * ((z2 - z0) * 2 + (z4 - z2) * 4 + (1 - z4) * 8) / 8))
        skip = float(np.sum(w * t0))
        r[part] = {"bitmac_rel_to_dense8": round(cost, 4), "token_skip_frac": round(skip, 4),
                   "elem_zero": round(float(np.sum(w * z0)), 4), "elem_fit4": round(float(np.sum(w * z4)), 4)}
        print(f"  [{part:11s}] MAC-weighted: zero {r[part]['elem_zero']:.3f}  fits4b {r[part]['elem_fit4']:.3f}  "
              f"token-skip {skip:.3f}  ideal tiered delta bit-MACs = {cost:.3f} x dense 8-bit")
    out["gaps"][int(g)] = r

root = os.path.dirname(os.path.abspath(DIRS[0].rstrip("/")))
json.dump(out, open(os.path.join(root, "vlm_delta_summary.json"), "w"), indent=1)

# per-layer figure
fig, axes = plt.subplots(1, 2, figsize=(14, 4.5), constrained_layout=True)
order = [i for i in lin]
for gi, g in enumerate(gaps):
    k = f"z0_g{g}"
    if not any(k in z for z in Z):
        continue
    for ax, m in zip(axes, ("z0", "z4")):
        A = np.nanmean(cat(f"{m}_g{g}")[:, order], 0)
        ax.plot(A, lw=1, label=f"gap {g}", color=plt.cm.viridis(gi / max(len(gaps) - 1, 1)))
for ax, m in zip(axes, ("fraction of elements with zero 8-bit delta", "fraction fitting 4-bit delta")):
    ax.set_title(m)
    ax.set_xticks(range(0, len(order), 8), [names[order[i]] for i in range(0, len(order), 8)], rotation=90, fontsize=6)
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
fig.savefig(os.path.join(root, "vlm_delta_layers.png"), dpi=130)
print(f"\nwrote {root}/vlm_delta_summary.json, vlm_delta_layers.png")
