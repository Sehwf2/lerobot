#!/usr/bin/env bash
# Nsight Compute roofline sets for the original pi0.5 (eager), one report per NVTX range.
cd /home/user_lerobot/lerobot
R=vla_benchmarks/nsight/reports
for rng in embed_prefix vlm_prefix denoise_step_9; do
  echo "$(date +%T) start $rng"
  CUDA_VISIBLE_DEVICES=${GPU:-3} ncu --profile-from-start off --nvtx --nvtx-include "$rng/" \
    --set roofline -o $R/pi05_ncu_$rng -f \
    .venv/bin/python vla_benchmarks/nsight/profile_pi05.py --iters 1 --warmup 2 > $R/pi05_ncu_$rng.log 2>&1
  echo "$(date +%T) done $rng: $(grep -c '==PROF== Profiling' $R/pi05_ncu_$rng.log) kernels"
done
echo ALL DONE
