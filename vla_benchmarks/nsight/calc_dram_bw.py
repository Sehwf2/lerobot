"""NVTX 구간별 GPU DRAM 대역폭 / SM Active 계산 (nsys GPU metrics 기반)

사용법:
  1) GPU metrics를 켜고 프로파일링
       nsys profile -t cuda,nvtx --gpu-metrics-devices=all ... -o pi05_nsys_gpumetrics python ...
  2) 리포트를 SQLite로 변환
       nsys export -t sqlite -o pi05_nsys_gpumetrics.sqlite pi05_nsys_gpumetrics.nsys-rep
  3) 이 스크립트 실행
       python calc_dram_bw.py reports/pi05_nsys_gpumetrics.sqlite
"""
import sqlite3
import sys

DB = sys.argv[1] if len(sys.argv) > 1 else "reports/pi05_nsys_gpumetrics.sqlite"
PEAK_GBPS = 1792  # RTX 5090 스펙 메모리 대역폭 (GB/s)

con = sqlite3.connect(DB)

# ── Step 1. metric 이름 → id 찾기 ─────────────────────────────
#   TARGET_INFO_GPU_METRICS : 어떤 카운터들이 기록됐는지 (id, 이름)
metric_id = {name: mid for mid, name in
             con.execute("SELECT DISTINCT metricId, metricName FROM TARGET_INFO_GPU_METRICS")}
DRAM_R = metric_id["DRAM Read Bandwidth [Throughput %]"]
DRAM_W = metric_id["DRAM Write Bandwidth [Throughput %]"]
SM     = metric_id["SMs Active [Throughput %]"]

# ── Step 2. 우리 모델이 돈 GPU 찾기 ─────────────────────────
#   --gpu-metrics-devices=all 이면 GPU마다 typeId가 다름.
#   SM Active 평균이 가장 높은 GPU = 우리 GPU (나머지는 idle이라 0)
gpu = max((avg, tid) for tid, avg in con.execute(
    "SELECT typeId, AVG(value) FROM GPU_METRICS WHERE metricId=? GROUP BY typeId", (SM,)))[1]
print(f"our GPU typeId = {gpu}\n")

# ── Step 3. 한 구간 [start, end] 안의 샘플 평균 ───────────────
#   GPU_METRICS : (timestamp, typeId, metricId, value)  — 0.1 ms마다 한 줄
def avg_metric(mid, start, end):
    return con.execute(
        "SELECT AVG(value) FROM GPU_METRICS "
        "WHERE typeId=? AND metricId=? AND timestamp BETWEEN ? AND ?",
        (gpu, mid, start, end)).fetchone()[0]

# ── Step 4. NVTX 구간별로 반복 (5회 추론 평균) ───────────────
#   NVTX_EVENTS : (text, start, end) — 코드에 넣은 range_push/pop 구간
STAGES = {
    "inference": "text = 'inference'",
    "embed":     "text = 'embed_prefix'",
    "prefix":    "text = 'vlm_prefix'",
    "denoise":   "text LIKE 'denoise_step%'",
}
print(f"{'stage':10s} {'DRAM R%':>8s} {'DRAM W%':>8s} {'합계%':>7s} {'GB/s':>7s} {'SM%':>6s}")
for stage, cond in STAGES.items():
    ranges = con.execute(f"SELECT start, end FROM NVTX_EVENTS WHERE {cond}").fetchall()
    r  = sum(avg_metric(DRAM_R, s, e) for s, e in ranges) / len(ranges)
    w  = sum(avg_metric(DRAM_W, s, e) for s, e in ranges) / len(ranges)
    sm = sum(avg_metric(SM,     s, e) for s, e in ranges) / len(ranges)
    # ── Step 5. % → GB/s 변환 ─────────────────────────────
    gbps = (r + w) / 100 * PEAK_GBPS
    print(f"{stage:10s} {r:8.1f} {w:8.1f} {r+w:7.1f} {gbps:7.0f} {sm:6.1f}")
