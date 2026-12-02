#!/usr/bin/env bash
# TASQ-style bit-shift precision: int4 floor storage -> int4/3/2 by right shift (same alpha, z), mid dequant.
# libero_10, 10 tasks x 20 eps, seed 1000; 2 runs per GPU on GPUs 1-3.
cd /home/user_lerobot/lerobot
D=./vla_benchmarks/quant_scripts
OUT=./eval_logs/quant4
run() {
  local gpu="$1" name="$2" sched="$3"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QSCHED="$sched" CUDA_VISIBLE_DEVICES=$gpu,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    .venv/bin/python "$D/eval_quant.py" \
    --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
    --policy.n_action_steps=10 --policy.device=cuda:0 \
    --env.type=libero --env.task=libero_10 \
    --eval.batch_size=1 --eval.n_episodes=20 --seed=1000 \
    --output_dir="$OUT/$name" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) done $name (GPU $gpu): $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$name.log" | tail -1) $(grep -c Traceback "$OUT/$name.log") tracebacks"
}
echo "$(date +%T) start"
run 1 shift4to2_channel "sh4to2c*10" &
run 2 shift4to3_channel "sh4to3c*10" &
run 3 shift4to4_channel "sh4to4c*10" &
sleep 90
run 1 shift4to2_g256 "sh4to2g256*10" &
run 2 shift4to3_g256 "sh4to3g256*10" &
run 3 shift4to4_g256 "sh4to4g256*10" &
wait
echo "ALL DONE"
