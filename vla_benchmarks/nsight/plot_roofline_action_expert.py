"""Stage-level roofline (nsys GPU metrics + PyTorch FLOP count), focus on the action expert.
Numbers: pi05_nsys_gpumetrics 1st inference (see calc_roofline_nsys.py / count_flops_pi05.py)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BW = 1.792          # TB/s  RTX 5090 DRAM (spec)
PEAK_BF16 = 209.0   # TFLOP/s bf16 Tensor dense (spec, approx)
PEAK_FP32 = 105.0   # TFLOP/s fp32 CUDA core (spec, approx)
RIDGE = PEAK_BF16 / BW

# action expert x10 (1st inference)
FLOP = 388.9e9; BYTES = 13.75e9; T_WALL = 106.17e-3; T_BUSY = 28.6e-3
oi = FLOP / BYTES                      # 28 FLOP/B
p_wall = FLOP / T_WALL / 1e12          # 3.7 TFLOP/s (GPU idle 포함)
p_busy = FLOP / T_BUSY / 1e12          # 13.6 TFLOP/s (커널 실행 중만)
p_roof = oi * BW                       # 50.7 TFLOP/s (memory roof)

INK, INK2, GRID, BLUE, GREY = "#191919", "#666666", "#e6e6e6", "#257de0", "#b3b3b3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2})
fig, ax = plt.subplots(figsize=(11, 6.6), dpi=160)
x = np.logspace(0, np.log10(3000), 400)
ax.plot(x, np.minimum(x * BW, PEAK_BF16), color=INK, lw=2.2, zorder=3)
ax.plot(x, np.minimum(x * BW, PEAK_FP32), color=INK2, lw=1.2, ls="--", zorder=2)
ax.axvline(RIDGE, color=GREY, lw=1, ls=":", zorder=1)
ax.text(RIDGE * 1.06, 0.55, f"ridge ≈ {RIDGE:.0f} FLOP/B", color=INK2, fontsize=11)
ax.text(1.25, 1.25 * BW * 1.35, "DRAM 1,792 GB/s", color=INK, fontsize=11, rotation=33)
ax.text(900, PEAK_BF16 * 1.12, "bf16 Tensor ~209 TFLOP/s", color=INK, fontsize=11, ha="center")
ax.text(900, PEAK_FP32 * 0.72, "fp32 ~105 TFLOP/s", color=INK2, fontsize=10, ha="center")

# context stages (grey)
for name, o, p in [("Vision", 119, 18.2), ("Prefix", 374, 142.3)]:
    ax.scatter(o, p, s=70, color=GREY, edgecolor="white", linewidth=2, zorder=4)
    ax.text(o * 1.12, p * 0.86, name, color=INK2, fontsize=11)

# action expert: measured -> busy-only -> roof
ax.vlines(oi, p_wall, p_roof, color=BLUE, lw=1.2, ls=(0, (2, 3)), zorder=3)
ax.scatter(oi, p_roof, s=60, facecolor="white", edgecolor=INK, linewidth=1.5, zorder=5)
ax.scatter(oi, p_busy, s=110, facecolor="white", edgecolor=BLUE, linewidth=2.2, zorder=5)
ax.scatter(oi, p_wall, s=130, color=BLUE, edgecolor="white", linewidth=2, zorder=6)
lx = oi * 0.80
ax.text(lx, p_wall, f"Action expert ×10 (measured)\n{p_wall:.1f} TFLOP/s · OI {oi:.0f}\nGPU idle 73 % included",
        color=INK, fontsize=11, va="center", ha="right", bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=7)
ax.text(lx, p_busy, f"kernel-busy time only\n{p_busy:.1f} TFLOP/s  (×{p_busy/p_wall:.1f})",
        color=INK, fontsize=11, va="center", ha="right", bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=7)
ax.text(lx, p_roof, f"memory roof @ OI {oi:.0f}\n{p_roof:.0f} TFLOP/s",
        color=INK, fontsize=11, va="center", ha="right", bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=7)
ax.annotate("", xy=(oi * 1.18, p_busy * 0.93), xytext=(oi * 1.18, p_wall * 1.08),
            arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.5))
ax.text(oi * 1.28, np.sqrt(p_wall * p_busy), "remove launch gaps\n(CUDA Graph · compile)", color=BLUE, fontsize=10.5, va="center")
ax.annotate("", xy=(oi * 1.18, p_roof * 0.93), xytext=(oi * 1.18, p_busy * 1.08),
            arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2))
ax.text(oi * 1.28, np.sqrt(p_busy * p_roof), "kernel efficiency\n(ncu · fusion)", color=INK2, fontsize=10.5, va="center")

ax.set_xscale("log"); ax.set_yscale("log")
ax.set_xlim(1, 3000); ax.set_ylim(0.5, 500)
ax.set_xlabel("Operational intensity (FLOP / DRAM byte)")
ax.set_ylabel("Performance (TFLOP/s)")
ax.grid(True, which="major", color=GRID, lw=0.8); ax.set_axisbelow(True)
for s in ("top", "right"): ax.spines[s].set_visible(False)
ax.set_title("π0.5 action expert — stage-level roofline (RTX 5090, eager, 1st inference)", color=INK, fontsize=14, loc="left", pad=12)
fig.text(0.01, 0.01, "FLOP: PyTorch FlopCounterMode · Bytes: nsys GPU metrics DRAM % × 1,792 GB/s · Time: nsys GPU projection · peaks are spec approximations",
         color=INK2, fontsize=9)
fig.tight_layout(rect=(0, 0.03, 1, 1))
out = "vla_benchmarks/nsight/figures/roofline_action_expert.png"
fig.savefig(out, facecolor="white")
print(out, f"oi={oi:.1f} wall={p_wall:.2f} busy={p_busy:.2f} roof={p_roof:.1f}")
