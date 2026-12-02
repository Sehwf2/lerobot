"""Which per-step signal best decides "stop denoising now" in pi0.5? (CPU analysis)
Inputs: eval_logs/attn_entropy_tokens/entropy_tokens.npy (frame, step, layer, head, token) and
eval_logs/early_exit/x0hat.npy / final.npy (same base noise). Exit after step k outputs x0hat_k; its error is
err_k = mean |x0hat_k - final| over executed tokens 0-9 x 7 dims (normalized). Signals available after step k:
  fixed      : none (step-only schedule)
  top1_value : per layer, max entropy over the 8 heads (best layer chosen on train)
  top1_head  : one (layer, head) entropy, chosen on train
  head_var   : per layer, variance of the 8 head entropies (best layer chosen on train)
  mean_ent   : mean entropy over layers and heads
  dx0        : |x0hat_k - x0hat_{k-1}| (no attention needed; k >= 2)
For each signal and step, log err is regressed on the signal (train fold); exit at the first k whose predicted
error <= eps; sweep eps -> (mean NFE, mean error). 2-fold CV over episodes (even / odd).
"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

E = np.load("eval_logs/attn_entropy_tokens/entropy_tokens.npy").astype(np.float32)[..., :10].mean(-1)   # (F,S,L,H)
X0, FIN = np.load("eval_logs/early_exit/x0hat.npy"), np.load("eval_logs/early_exit/final.npy")
F, S, L, Hh = E.shape
err = np.abs(X0[:, :, :10] - FIN[:, None, :10]).mean((2, 3))                                            # (F,S)
dx0 = np.full((F, S), np.nan); dx0[:, 1:] = np.abs(X0[:, 1:, :10] - X0[:, :-1, :10]).mean((2, 3))
ep = np.array([s["episode"] for s in torch.load("eval_logs/quant13/rollouts_bf16.pt", map_location="cpu", weights_only=False)["samples"]])
folds = [(ep % 2 == 0, ep % 2 == 1), (ep % 2 == 1, ep % 2 == 0)]
rank = lambda a: np.argsort(np.argsort(a, kind="stable"), kind="stable").astype(float)
rho = lambda a, b: float(np.corrcoef(rank(a), rank(b))[0, 1])
le = np.log(err + 1e-6)

def feature_sets(tr):
    """returns {name: (F,S) feature array}, choices made on train rows `tr` only (pooled over steps 1..9)."""
    top1 = E.max(3)                                   # (F,S,L)
    var = E.var(3)                                    # (F,S,L)
    def best_layer(A):
        sc = [np.mean([abs(rho(A[tr, s, l], le[tr, s])) for s in range(S - 1)]) for l in range(L)]
        return int(np.argmax(sc))
    lt, lv = best_layer(top1), best_layer(var)
    sc = np.array([[np.mean([abs(rho(E[tr, s, l, h], le[tr, s])) for s in range(S - 1)]) for h in range(Hh)] for l in range(L)])
    bl, bh = np.unravel_index(sc.argmax(), sc.shape)
    return {"fixed": np.zeros((F, S)), "top1_value": top1[:, :, lt], "top1_head": E[:, :, bl, bh],
            "head_var": var[:, :, lv], "mean_ent": E.mean((2, 3)), "dx0": dx0}, {"top1_value_layer": lt, "head_var_layer": lv,
            "top1_head": [int(bl), int(bh)]}

def predict(feat, tr):
    """per-step 1-D linear fit of log err on feat (train), predicted log err for all frames; step 10 error is 0."""
    P = np.zeros((F, S))
    for s in range(S - 1):
        x = feat[:, s]
        if np.isnan(x).all() or np.nanstd(x[tr]) == 0:
            P[:, s] = le[tr, s].mean()
            continue
        x = np.nan_to_num(x, nan=np.nanmean(x[tr]))
        b = np.polyfit(x[tr], le[tr, s], 1)
        P[:, s] = np.polyval(b, x)
    P[:, S - 1] = -np.inf
    return P

eps_grid = np.quantile(le[:, :S - 1], np.linspace(0, 1, 60))
curves, rhos, choices = {}, {}, []
for tr, te in folds:
    fs, ch = feature_sets(tr); choices.append(ch)
    for name, feat in fs.items():
        P = predict(feat, tr)
        pts = []
        for e in eps_grid:
            k = np.argmax(P[te] <= e, axis=1)                 # first step whose predicted error <= eps
            pts.append(((k + 1).mean(), err[te][np.arange(te.sum()), k].mean()))
        curves.setdefault(name, []).append(np.array(pts))
        if name != "fixed":
            rhos.setdefault(name, []).append([rho(np.nan_to_num(feat[te, s], nan=0), err[te, s]) if not np.isnan(feat[te, s]).all() else np.nan
                                              for s in range(S - 1)])
# fixed schedule exact points and per-frame oracle
fixed_pts = np.array([(k + 1, err[:, k].mean()) for k in range(S)])
def at_nfe(curve, target):                                   # error at a given mean NFE (interpolated, mean over folds)
    out = []
    for c in curve:
        c = c[np.argsort(c[:, 0])]
        out.append(np.interp(target, c[:, 0], c[:, 1]))
    return float(np.mean(out))
targets = [3, 4, 5, 6, 7]
table = {name: [round(at_nfe(c, t), 4) for t in targets] for name, c in curves.items()}
table["fixed (exact)"] = [round(float(np.interp(t, fixed_pts[:, 0], fixed_pts[:, 1])), 4) for t in targets]
summary = {"err_by_exit_step_mean": err.mean(0).round(4).tolist(), "err_by_exit_step_p90": np.percentile(err, 90, 0).round(4).tolist(),
           "spearman_signal_vs_err_per_step(test, mean of folds)": {k: np.nanmean(v, 0).round(3).tolist() for k, v in rhos.items()},
           "mean_error_at_mean_NFE": {"NFE": targets, **table}, "choices_per_fold": choices}
json.dump(summary, open("eval_logs/early_exit/summary.json", "w"), indent=1)

INK, INK2, GRID = "#1f2328", "#57606a", "#d0d7de"
COL = {"fixed": "#57606a", "top1_value": "#0969da", "top1_head": "#8250df", "head_var": "#bf8700", "mean_ent": "#1a7f37", "dx0": "#cf222e"}
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
ax = axes[0]
for name, c in curves.items():
    xs = np.linspace(1.5, 9.5, 40); ys = [at_nfe(c, x) for x in xs]
    ax.plot(xs, ys, color=COL[name], lw=2, label=name)
ax.plot(fixed_pts[:, 0], fixed_pts[:, 1], "o", color="#57606a", ms=4)
ax.set_yscale("log"); ax.set_xlabel("mean denoise steps actually run (NFE)", color=INK2); ax.set_ylabel("mean action error vs 10-step output", color=INK2)
ax.set_title("early exit: error vs compute (2-fold CV over episodes)", color=INK, fontsize=11); ax.grid(True, color=GRID, lw=.6); ax.legend(fontsize=9, frameon=False)
ax = axes[1]
for name, v in rhos.items():
    ax.plot(range(1, S), np.nanmean(v, 0), "-o", color=COL[name], lw=2, ms=4, label=name)
ax.axhline(0, color=INK2, lw=.8); ax.set_xlabel("exit step k", color=INK2); ax.set_ylabel("Spearman(signal_k, err_k), test folds", color=INK2)
ax.set_title("how well each signal ranks frames by exit error", color=INK, fontsize=11); ax.grid(True, color=GRID, lw=.6); ax.legend(fontsize=9, frameon=False)
fig.tight_layout(); fig.savefig("eval_logs/early_exit/early_exit.png", dpi=150, facecolor="white")
print(json.dumps(summary, indent=1))
