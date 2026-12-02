#!/usr/bin/env bash
# Closed-loop: range-anchored BCQ r=1.75, per-channel, 2-bit. libero_10, 200 eps, seed 1000.
cd /home/user_lerobot/lerobot
GPU=$1; OUT=./eval_logs/quant4; name=rbcq175_2bit_channel
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QSCHED="rbcq1.75_2c*10" CUDA_VISIBLE_DEVICES=$GPU,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
  .venv/bin/python ./vla_benchmarks/quant_scripts/eval_quant.py \
  --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
  --policy.n_action_steps=10 --policy.device=cuda:0 \
  --env.type=libero --env.task=libero_10 \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=1000 \
  --output_dir="$OUT/$name" > "$OUT/$name.log" 2>&1
echo "$(date +%T) done $name (GPU $GPU): $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$name.log" | tail -1) $(grep -c Traceback "$OUT/$name.log") tracebacks"
