"""Entropy-only figures for action-token queries 2, 5, 10, 15 from entropy_closed.py, split by episode outcome.

Inputs: <run_dir>/entropy_inferences.npz and <run_dir>/eval_info.json (lerobot-eval; per-task success lists in
rollout order). Inferences are mapped to rollouts by order of appearance of the episode counter (lerobot-eval calls
policy.reset() once before the first rollout as well).
Figures (normalized entropy, 0 = one key, 1 = uniform over valid keys):
  1_layer_head.png        per token: layer x head, mean over steps and all inferences
  2_step_layer_head.png   rows = token, cols = denoise step: layer x head maps
  3_fail_minus_success.png per token: layer x head, (failed - successful) episode means, |t| >= 3 boxed
  4_steps_by_outcome.png  per token: entropy vs denoise step for failed / successful episodes (mean over layers & heads,
                          and the 3 heads with the largest |t|)
Statistics are episode-level: each episode's inferences are averaged first; Welch t between failed and successful
episodes.
usage: python entropy_plots.py <run_dir>
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUN = Path(sys.argv[1])
d = np.load(RUN / "entropy_inferences.npz")
E, epi = d["E"].astype(np.float32), d["episode"]
TOK = [int(t) for t in d["tokens"]]
N, S, L, Hh, K = E.shape
info = json.load(open(RUN / "eval_info.json"))
succ, task_of = [], []
for t in info["per_task"]:
    succ += [bool(x) for x in t["metrics"]["successes"]]
    task_of += [t["task_id"]] * len(t["metrics"]["successes"])
order = list(dict.fromkeys(epi.tolist()))                    # rollout index by first appearance
assert len(order) == len(succ), f"{len(order)} rollouts with inferences vs {len(succ)} episodes in eval_info"
roll = np.array([order.index(e) for e in epi])
ok = np.array(succ)
nE = len(succ)
EP = np.stack([E[roll == r].mean(0) for r in range(nE)])     # (episodes, S, L, H, K) episode means
F_, S_ = ~ok, ok
nf, ns = int(F_.sum()), int(S_.sum())
print(f"{nE} episodes: {ns} success, {nf} failure; {N} inferences")

INK, INK2 = "#1f2328", "#57606a"
OUT = RUN / "plots"
OUT.mkdir(exist_ok=True)


def heat(ax, M, title, cmap="Blues", vmin=None, vmax=None, annot=True, box=None):
    im = ax.imshow(M, aspect="auto", cmap=cmap, origin="lower", vmin=vmin, vmax=vmax)
    if annot:
        rng = (vmax - vmin) if vmin is not None else (np.nanmax(M) - np.nanmin(M) + 1e-9)
        for l in range(L):
            for h in range(Hh):
                dark = abs(M[l, h] - (0 if cmap == "RdBu_r" else vmin or 0)) > 0.6 * (rng if cmap != "RdBu_r" else vmax)
                ax.text(h, l, f"{M[l, h]:.2f}", ha="center", va="center", fontsize=5.5, color="white" if dark else INK)
    if box is not None:
        for l, h in zip(*np.where(box)):
            ax.add_patch(plt.Rectangle((h - .5, l - .5), 1, 1, fill=False, ec="#1f2328", lw=1.4))
    ax.set_xticks(range(Hh)); ax.set_yticks(range(L)); ax.tick_params(labelsize=6, colors=INK2)
    ax.set_title(title, fontsize=9, color=INK)
    return im


# 1) layer x head per token
Mall = E.mean((0, 1))                                          # (L, H, K)
vmin, vmax = np.percentile(Mall[..., :4], 1), np.percentile(Mall[..., :4], 99)
fig, axes = plt.subplots(1, 4, figsize=(18, 6.4), sharey=True)
for j, t in enumerate(TOK):
    im = heat(axes[j], Mall[:, :, j], f"token {t}", vmin=vmin, vmax=vmax)
    axes[j].set_xlabel("head", color=INK2)
axes[0].set_ylabel("expert layer", color=INK2)
fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="normalized entropy")
fig.suptitle(f"attention entropy of action-token queries 2/5/10/15 (mean over 10 steps, {N} inferences, {nE} episodes)", color=INK)
fig.savefig(OUT / "1_layer_head.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.close(fig)

# 2) per token x per step
Mst = E.mean(0)                                                # (S, L, H, K)
fig, axes = plt.subplots(4, S, figsize=(S * 2.1, 4 * 2.9), sharex=True, sharey=True)
for j, t in enumerate(TOK):
    for s in range(S):
        im = heat(axes[j, s], Mst[s, :, :, j], f"token {t}  step {s + 1}", vmin=vmin, vmax=vmax, annot=False)
    axes[j, 0].set_ylabel(f"token {t}\nexpert layer", color=INK2, fontsize=8)
for s in range(S):
    axes[-1, s].set_xlabel("head", color=INK2, fontsize=8)
fig.colorbar(im, ax=axes, fraction=0.01, pad=0.01, label="normalized entropy")
fig.suptitle("attention entropy per denoise step (columns, step 1 = pure noise) for queries 2/5/10/15 (rows): layer x head",
             color=INK)
fig.savefig(OUT / "2_step_layer_head.png", dpi=130, facecolor="white", bbox_inches="tight"); plt.close(fig)

summary = {"episodes": nE, "success": ns, "failure": nf, "inferences": int(N),
           "failed_episodes": [{"rollout": int(r), "task_id": int(task_of[r]), "n_inferences": int((roll == r).sum())}
                               for r in np.where(F_)[0]]}
if nf >= 2 and ns >= 2:
    a, b = EP[F_].mean(1), EP[S_].mean(1)                     # mean over steps -> (n, L, H, K)
    diff = a.mean(0) - b.mean(0)
    se = np.sqrt(a.var(0, ddof=1) / nf + b.var(0, ddof=1) / ns)
    tstat = diff / np.maximum(se, 1e-9)
    # 3) fail - success per token
    lim = np.percentile(np.abs(diff[..., :4]), 99)
    fig, axes = plt.subplots(1, 4, figsize=(18, 6.4), sharey=True)
    for j, t in enumerate(TOK):
        im = heat(axes[j], diff[:, :, j], f"token {t}: failed - successful", cmap="RdBu_r", vmin=-lim, vmax=lim,
                  box=np.abs(tstat[:, :, j]) >= 3)
        axes[j].set_xlabel("head", color=INK2)
    axes[0].set_ylabel("expert layer", color=INK2)
    fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01, label="entropy difference")
    fig.suptitle(f"entropy in failed ({nf}) minus successful ({ns}) episodes, episode-level means; box = |Welch t| >= 3  "
                 "(red: failures attend more diffusely)", color=INK)
    fig.savefig(OUT / "3_fail_minus_success.png", dpi=150, facecolor="white", bbox_inches="tight"); plt.close(fig)
    # 4) step curves by outcome
    fig, axes = plt.subplots(2, 4, figsize=(18, 7.5), sharex=True)
    xs = np.arange(1, S + 1)
    for j, t in enumerate(TOK):
        ax = axes[0, j]
        for grp, c, lbl in ((S_, "#0969da", f"success ({ns})"), (F_, "#cf222e", f"failure ({nf})")):
            y = EP[grp][..., j].mean((2, 3))                   # (n, S)
            m, e = y.mean(0), y.std(0, ddof=1) / np.sqrt(len(y))
            ax.plot(xs, m, "-o", color=c, ms=3, lw=2, label=lbl); ax.fill_between(xs, m - e, m + e, color=c, alpha=.15)
        ax.set_title(f"token {t}: mean over layers & heads", fontsize=9, color=INK); ax.legend(fontsize=7, frameon=False)
        ax = axes[1, j]
        top = np.dstack(np.unravel_index(np.argsort(-np.abs(tstat[:, :, j]).ravel())[:3], (L, Hh)))[0]
        for (l, h), c in zip(top, ("#8250df", "#bf8700", "#1a7f37")):
            for grp, ls in ((S_, "-"), (F_, "--")):
                ax.plot(xs, EP[grp][:, :, l, h, j].mean(0), ls, color=c, lw=1.8,
                        label=f"L{l} h{h} ({'succ' if grp is S_ else 'fail'}, t={tstat[l, h, j]:.1f})")
        ax.set_title(f"token {t}: 3 heads with largest |t|", fontsize=9, color=INK); ax.legend(fontsize=6, frameon=False)
        ax.set_xlabel("denoise step", color=INK2)
    for ax in axes.flat:
        ax.grid(True, color="#d0d7de", lw=.6); ax.set_xticks(xs)
    axes[0, 0].set_ylabel("normalized entropy", color=INK2); axes[1, 0].set_ylabel("normalized entropy", color=INK2)
    fig.suptitle("entropy over denoise steps, failed vs successful episodes (band: ±1 s.e. over episodes)", color=INK)
    fig.tight_layout(); fig.savefig(OUT / "4_steps_by_outcome.png", dpi=150, facecolor="white"); plt.close(fig)
    for j, t in enumerate(TOK):
        o = np.argsort(-np.abs(tstat[:, :, j]).ravel())[:5]
        summary[f"token{t}_top_heads(layer,head,diff,t)"] = [(int(k // Hh), int(k % Hh), round(float(diff[..., j].ravel()[k]), 4),
                                                             round(float(tstat[..., j].ravel()[k]), 2)) for k in o]
        summary[f"token{t}_n_heads_abs_t_ge_3"] = int((np.abs(tstat[:, :, j]) >= 3).sum())
        summary[f"token{t}_mean_diff_all"] = round(float(diff[..., j].mean()), 4)
json.dump(summary, open(OUT / "summary.json", "w"), indent=1)
print(json.dumps(summary, indent=1))
