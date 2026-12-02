"""nsys(GPU metrics) + FLOP 카운트로 stage별 roofline 점 계산 (근사)

  시간  : NVTX 구간 안에서 launch된 커널들의 GPU 실행 구간 (첫 커널 시작 ~ 마지막 커널 끝)
  Byte  : 그 GPU 구간의 (DRAM Read % + Write %) 평균 × 1,792 GB/s × 시간
  FLOP  : count_flops_pi05.py 결과 (PyTorch FlopCounterMode)
  → 연산 강도 OI = FLOP / Byte,  달성 성능 = FLOP / 시간

Usage: python calc_roofline_nsys.py reports/pi05_nsys_gpumetrics.sqlite
"""
import sqlite3
import sys
from collections import defaultdict

DB = sys.argv[1] if len(sys.argv) > 1 else "reports/pi05_nsys_gpumetrics.sqlite"
PEAK_BW = 1792e9                                                   # RTX 5090 DRAM (B/s)
FLOP = {"embed_prefix": 660.5e9, "vlm_prefix": 3975.0e9, "denoise": 38.9e9}  # count_flops_pi05.py

c = sqlite3.connect(DB)
mid = {n: i for i, n in c.execute("SELECT DISTINCT metricId, metricName FROM TARGET_INFO_GPU_METRICS")}
R, W, SM = (mid["DRAM Read Bandwidth [Throughput %]"], mid["DRAM Write Bandwidth [Throughput %]"],
            mid["SMs Active [Throughput %]"])
gpu = max((a, t) for t, a in c.execute(
    "SELECT typeId, AVG(value) FROM GPU_METRICS WHERE metricId=? GROUP BY typeId", (SM,)))[1]


def avg(m, s, e):
    return c.execute("SELECT AVG(value) FROM GPU_METRICS WHERE typeId=? AND metricId=? "
                     "AND timestamp BETWEEN ? AND ?", (gpu, m, s, e)).fetchone()[0]


res = defaultdict(list)
for text, s, e, tid in c.execute(
        "SELECT text, start, end, globalTid FROM NVTX_EVENTS "
        "WHERE text IN ('embed_prefix','vlm_prefix') OR text LIKE 'denoise_step%'").fetchall():
    stage = "denoise" if text.startswith("denoise") else text
    # NVTX(CPU) 구간 안의 CUDA API 호출 → correlationId → 실제 GPU 커널 실행 구간
    gs, ge = c.execute(
        "SELECT MIN(k.start), MAX(k.end) FROM CUPTI_ACTIVITY_KIND_RUNTIME r "
        "JOIN CUPTI_ACTIVITY_KIND_KERNEL k ON r.correlationId = k.correlationId "
        "WHERE r.globalTid=? AND r.start BETWEEN ? AND ?", (tid, s, e)).fetchone()
    t = (ge - gs) / 1e9
    res[stage].append((t, (avg(R, gs, ge) + avg(W, gs, ge)) / 100 * PEAK_BW * t))

print(f"{'stage':13s} {'GPU ms':>7s} {'GB':>6s} {'GB/s':>6s} {'GFLOP':>7s} {'TFLOP/s':>8s} {'OI(F/B)':>8s}")
for stage, v in res.items():
    t = sum(x[0] for x in v) / len(v)
    b = sum(x[1] for x in v) / len(v)
    f = FLOP[stage]
    print(f"{stage:13s} {t*1e3:7.2f} {b/1e9:6.2f} {b/t/1e9:6.0f} {f/1e9:7.1f} {f/t/1e12:8.1f} {f/b:8.0f}")
