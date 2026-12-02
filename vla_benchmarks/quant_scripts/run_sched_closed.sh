#!/usr/bin/env bash
# Stage 3 closed-loop: per-step bit schedules. usage: run_sched_closed.sh <gpu> <name> <QSCHED>
cd /home/user_lerobot/lerobot
GPU=$1; NAME=$2; Q=$3; OUT=./eval_logs/quant5
VIS="$GPU,0"; [ "$GPU" = 0 ] && VIS=0
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QSCHED="$Q" CUDA_VISIBLE_DEVICES=$VIS MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
  .venv/bin/python ./vla_benchmarks/quant_scripts/eval_quant.py \
  --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
  --policy.n_action_steps=10 --policy.device=cuda:0 \
  --env.type=libero --env.task=libero_10 \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=1000 \
  --output_dir="$OUT/$NAME" > "$OUT/$NAME.log" 2>&1
echo "$(date +%T) done $NAME (GPU $GPU): $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$NAME.log" | tail -1) $(grep -c Traceback "$OUT/$NAME.log") tracebacks" >> $OUT/sched_closed.out
