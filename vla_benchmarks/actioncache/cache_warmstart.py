"""Cache-retrieved warm start for Picard iteration on pi0.5 (VLABench): ActionCache-style retrieval by VLM prefix
similarity, but the retrieved entry stores the FULL denoising trajectory and its noise, and is used only as the
initial guess of Picard iteration (a wrong hit costs iterations, not a wrong action).

Motivation (eval_logs/picard/warmstart_summary.json): the old "oracle" guess (exact final action + straight line
between x_0 and it) still needed K~3 -> the bottleneck is path curvature, not the endpoint. Reusing a stored
trajectory together with ITS noise x_0 gives a curved guess that is exact if the observation is the same.

Runs vla_benchmarks/actioncache/vlabench_eval.py unchanged (--phase test --mode base); the robot is always driven by
the normal sequential 10-step Euler chunk (same RNG draws as base), so episodes / success are those of base.

--cw_mode record   per inference store keys + x_0 + trajectory x_0..x_10 (11, H, 32) -> <out>/cw_record.pt
                   (run on prefill seeds: --seed_base 100000)
--cw_mode shadow   additionally, per inference, Picard from several guesses, logging err/conv for k = 1..KMAX:
    zero      x_i^0 = x_0                         (reference: sequential from the base x_0)
    onestep   line guess, a_hat = x_0 - v(x_0, 1)  (+1 forward)
    prev      noise := previous inference's x_0 of this episode, guess := its trajectory (H = 10 = executed, so
              no chunk shift); reference: sequential from that noise
    nn_<key>  noise := retrieved entry's x_0, guess := its trajectory; reference: sequential from that noise
              keys: ac500 (paper: sparse ternary projection of the flattened prefix output, d=500, p=0.01, seed 42),
                    ac128 (first 128 rows of the same R), mean (mean of valid prefix outputs, 2048),
                    seg (per-segment means, 3 cameras + language, 4 x 2048, each segment L2-normalized)
    err[k] = mean |a_k - a_ref| (10 actions x 7 dims, normalized space); err[0] = the guess's own final action
    (= what direct reuse of the retrieved chunk would execute); conv[k] = max_i rms(x_i^k - x_i^{k-1}) (7 dims).
    Cache = --cw_cache <record.pt>[,<record.pt>...], successful episodes only (--cw_all to keep all).
usage (VLABench venv, idle GPU):
  CUDA_VISIBLE_DEVICES=<g> MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/vlabench/.venv/bin/python \
      vla_benchmarks/actioncache/cache_warmstart.py --cw_mode record --phase test --mode base --nfe 10 \
      --seed_base 100000 --episodes 6 --tasks <a,b,..> --noise_seed 0 --out <dir>
"""

import atexit
import glob
import json
import os
import runpy
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import actioncache  # noqa: E402


def _pop(name, default, cast=str, flag=False):
    if name in sys.argv:
        i = sys.argv.index(name)
        if flag:
            del sys.argv[i]
            return True
        v = cast(sys.argv[i + 1])
        del sys.argv[i:i + 2]
        return v
    return default


MODE = _pop("--cw_mode", "record")
CACHE_IN = _pop("--cw_cache", "")
USE_ALL = _pop("--cw_all", False, flag=True)
KMAX = _pop("--cw_kmax", 6, int)
assert MODE in ("record", "shadow")
OUT = next((sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--out"), ".")
T, DT, NEXEC, AREAL = 10, 0.1, 10, 7
SEG = [(0, 256), (256, 512), (512, 768), (768, 968)]          # 3 cameras x 256 image tokens + 200 language tokens
KEYS = ("ac500", "ac128", "mean", "seg")
INITS = ("zero", "onestep", "prev") + tuple(f"nn_{k}" for k in KEYS)
R = {"rec": [], "episode": -1, "prev": None, "err": [], "conv": [], "sim": [], "nn_src": [], "dist": [], "upd": [], "raw": []}
NRAW = 8                                                  # inferences per run whose full Picard states are saved
PROJ = []
GEN = torch.Generator(device="cuda")
GEN.manual_seed(1234)


def keys_of(h, pad):
    """h: (1, 968, 2048) prefix output; pad: (1, 968) valid mask. Returns dict of 1-D fp32 keys (unnormalized)."""
    if not PROJ:
        PROJ.append(actioncache.SparseTernaryProjection(h.numel(), 500, 0.01, 42, h.device))
    k500 = PROJ[0](h)
    hv = h[0].float() * pad[0, :, None].float()
    mean = hv.sum(0) / pad[0].float().sum().clamp_min(1)
    segs = []
    for a, b in SEG:
        s = hv[a:b].sum(0) / pad[0, a:b].float().sum().clamp_min(1)
        segs.append(s / s.norm().clamp_min(1e-12))
    return {"ac500": k500, "ac128": k500[:128], "mean": mean, "seg": torch.cat(segs)}


def load_cache():
    """Concatenate record files; keep entries of successful episodes (success read from the run's jsonl)."""
    ks = {k: [] for k in KEYS}
    x0s, trajs, src = [], [], []
    for path in CACHE_IN.split(","):
        d = torch.load(path, weights_only=False)
        succ = {}
        for jf in glob.glob(os.path.join(os.path.dirname(path), "*.jsonl")):
            for line in open(jf):
                if line.strip():
                    r = json.loads(line)
                    succ[(r["task"], r["episode"])] = bool(r.get("success", False))
        for e in d:
            if USE_ALL or succ.get((e["task"], e["episode"]), False):
                for k in KEYS:
                    ks[k].append(e["keys"][k].float())
                x0s.append(e["x0"].float())
                trajs.append(e["traj"].float())
                src.append((e["task"], e["episode"], e["idx"]))
    C = {k: torch.stack(v).cuda() for k, v in ks.items()}
    C = {k: v / v.norm(dim=1, keepdim=True).clamp_min(1e-12) for k, v in C.items()}
    print(f"[cw] cache: {len(x0s)} entries from {CACHE_IN} ({'all' if USE_ALL else 'successful'} episodes)", flush=True)
    return C, torch.stack(x0s).cuda(), torch.stack(trajs).cuda(), src


CACHE = load_cache() if MODE == "shadow" else None


@torch.no_grad()
def predict_chunk(self, batch, noise=None):
    assert self.cache is None and noise is None, "wraps the base sampler only"
    agent = sys.modules["__main__"].__dict__["agent"]
    ev_task = sys.modules["__main__"].__dict__.get("task")
    ev_ep = sys.modules["__main__"].__dict__.get("i")
    if len(agent.log) == 0:
        R["episode"] += 1
        R["prev"] = None
    st = actioncache.StepTimes()
    pad, pkv, h = self._prefix(batch, st)
    m = self.model
    shape = (1, self.H, self.mcfg.max_action_dim)
    x0 = m.sample_noise(shape, self.dev)                      # same RNG draw as the base path
    ts = torch.tensor([1.0 - i / T for i in range(T)], dtype=torch.float32, device=self.dev)

    def seq_traj(xs):
        traj, x = [xs], xs
        for i in range(T):
            v = m.denoise_step(prefix_pad_masks=pad, past_key_values=pkv, x_t=x, timestep=ts[i:i + 1])
            x = x - DT * v
            traj.append(x)
        return torch.cat(traj, 0)                             # (11, H, D)

    traj = seq_traj(x0)                                       # == base Euler (same math, batch 1)
    out = traj[-1:]
    keys = keys_of(h, pad)
    R["rec"].append({"task": ev_task, "episode": ev_ep, "idx": len(agent.log),
                     "keys": {k: v.half().cpu() for k, v in keys.items()},
                     "x0": x0[0].half().cpu(), "traj": traj.half().cpu()})
    if MODE == "shadow":
        shadow(m, pad, pkv, ts, x0, traj, keys, seq_traj)
    R["prev"] = (x0, traj)
    st.nfe = T
    return out[:, :, : self.policy.config.output_features["action"].shape[0]], st


def shadow(m, pad, pkv, ts, x0, traj, keys, seq_traj):
    padB = pad.expand(T, -1)
    from transformers import DynamicCache
    pkvB = DynamicCache(tuple((k.expand(T, -1, -1, -1).contiguous(), v.expand(T, -1, -1, -1).contiguous(), sw)
                              for k, v, sw in pkv))
    C, cx0, ctraj, _ = CACHE
    cases = {}            # name -> (noise (1,H,D), guess x_0..x_9 (T,H,D), reference traj (11,H,D), guess's final action)
    cases["zero"] = (x0, x0.expand(T, -1, -1).clone(), traj, None)
    v0 = (x0 - traj[1:2]) / DT
    a_hat = (x0 - v0)[0]
    g = x0.expand(T, -1, -1).clone()
    g[:, :, :AREAL] = ts[:, None, None] * x0[:, :, :AREAL] + (1 - ts[:, None, None]) * a_hat[None, :, :AREAL]
    cases["onestep"] = (x0, g, traj, a_hat)
    if R["prev"] is not None:
        px0, ptraj = R["prev"]
        cases["prev"] = (px0, ptraj[:T].clone(), seq_traj(px0), ptraj[T])
    sims, srcs = [], []
    for k in KEYS:
        q = keys[k] / keys[k].norm().clamp_min(1e-12)
        s, j = (C[k] @ q).max(0)
        j = int(j)
        sims.append(float(s))
        srcs.append(j)
        nx0 = cx0[j:j + 1].to(x0.dtype)
        cases[f"nn_{k}"] = (nx0, ctraj[j, :T].to(x0.dtype).clone(), seq_traj(nx0), ctraj[j, T])
    E = np.full((len(INITS), KMAX + 1), np.nan, np.float32)
    Cv = np.full((len(INITS), KMAX + 1), np.nan, np.float32)
    D = np.full((len(INITS), KMAX + 1, T + 1), np.nan, np.float32)   # rms over 7 dims vs reference x_i, per k, i
    U = np.full((len(INITS), KMAX + 1, T + 1), np.nan, np.float32)   # rms update x_i^k - x_i^{k-1}
    raw = torch.full((len(INITS), KMAX + 1, T + 1, x0.shape[1], AREAL), float("nan")) if len(R["raw"]) < NRAW else None
    refs = {}
    for ii, name in enumerate(INITS):
        if name not in cases:
            continue
        nz, X, ref_traj, gfin = cases[name]
        ref = ref_traj[-1, :NEXEC, :AREAL].float()
        refs[name] = ref_traj[:, :, :AREAL].float().cpu()
        if gfin is not None:                                  # guess's own final action (= direct reuse)
            E[ii, 0] = float((gfin[:NEXEC, :AREAL].float() - ref).abs().mean())
        X[0] = nz[0]
        def full(Xs, last):                                   # (11, H, D): x_0..x_9 of the iterate + x_10
            return torch.cat([Xs, last[None].to(Xs.dtype)], 0)
        cur = full(X, gfin if gfin is not None else X[-1])
        D[ii, 0] = (cur - ref_traj)[:, :, :AREAL].float().pow(2).mean((1, 2)).sqrt().cpu().numpy()
        if gfin is None:
            D[ii, 0, T] = np.nan
        if raw is not None:
            raw[ii, 0] = cur[:, :, :AREAL].float().cpu()
        for kk in range(1, KMAX + 1):
            V = m.denoise_step(prefix_pad_masks=padB, past_key_values=pkvB, x_t=X, timestep=ts)
            cum = nz - DT * torch.cumsum(V, 0)
            Xn = torch.cat([nz, cum[:-1]], 0)
            Cv[ii, kk] = float((Xn - X)[:, :, :AREAL].float().pow(2).mean((1, 2)).sqrt().max())
            E[ii, kk] = float((cum[-1, :NEXEC, :AREAL].float() - ref).abs().mean())
            new = full(Xn, cum[-1])
            D[ii, kk] = (new - ref_traj)[:, :, :AREAL].float().pow(2).mean((1, 2)).sqrt().cpu().numpy()
            U[ii, kk] = (new - cur)[:, :, :AREAL].float().pow(2).mean((1, 2)).sqrt().cpu().numpy()
            if raw is not None:
                raw[ii, kk] = new[:, :, :AREAL].float().cpu()
            cur, X = new, Xn
    R["dist"].append(D)
    R["upd"].append(U)
    if raw is not None:
        R["raw"].append({"picard": raw, "ref": refs, "inits": INITS})
    R["err"].append(E)
    R["conv"].append(Cv)
    R["sim"].append(sims)
    R["nn_src"].append(srcs)
    if len(R["err"]) % 50 == 0:
        e = np.nanmean(np.stack(R["err"]), 0)
        print(f"[cw] {len(R['err'])} inf | err k=0,1,2,3: " + " | ".join(
            f"{n} {e[j, 0]:.3f} {e[j, 1]:.3f} {e[j, 2]:.3f} {e[j, 3]:.3f}" for j, n in enumerate(INITS)), flush=True)


actioncache.CachedPI05Sampler.predict_chunk = predict_chunk


@atexit.register
def _dump():
    if R["rec"]:
        torch.save(R["rec"], os.path.join(OUT, "cw_record.pt"))
        print(f"[cw] saved {len(R['rec'])} records", flush=True)
    if R["err"]:
        if R["raw"]:
            torch.save(R["raw"], os.path.join(OUT, "cw_raw.pt"))
        np.savez(os.path.join(OUT, "cw_shadow.npz"), err=np.stack(R["err"]), conv=np.stack(R["conv"]),
                 dist=np.stack(R["dist"]), upd=np.stack(R["upd"]),
                 sim=np.array(R["sim"]), nn_src=np.array(R["nn_src"]), inits=np.array(INITS), keys=np.array(KEYS))
        print(f"[cw] saved shadow for {len(R['err'])} inferences", flush=True)


sys.argv[0] = os.path.join(HERE, "vlabench_eval.py")
runpy.run_path(sys.argv[0], run_name="__main__")
