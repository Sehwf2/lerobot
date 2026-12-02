#!/usr/bin/env bash
# Closed-loop: range-anchored BCQ r=1.75, per-channel, 3-bit (GPU 2) and 4-bit (GPU 3). libero_10, 200 eps, seed 1000.
cd /home/user_lerobot/lerobot
OUT=./eval_logs/quant4
run() {
  local gpu="$1" bits="$2" name="rbcq175_${2}bit_channel"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QSCHED="rbcq1.75_${bits}c*10" CUDA_VISIBLE_DEVICES=$gpu,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    .venv/bin/python ./vla_benchmarks/quant_scripts/eval_quant.py \
    --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
    --policy.n_action_steps=10 --policy.device=cuda:0 \
    --env.type=libero --env.task=libero_10 \
    --eval.batch_size=1 --eval.n_episodes=20 --seed=1000 \
    --output_dir="$OUT/$name" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) done $name (GPU $gpu): $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$name.log" | tail -1) $(grep -c Traceback "$OUT/$name.log") tracebacks"
}
echo "$(date +%T) start"
run 2 3 & sleep 30; run 3 4 & wait
echo "ALL DONE"
