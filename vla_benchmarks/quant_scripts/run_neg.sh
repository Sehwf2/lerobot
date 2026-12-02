#!/usr/bin/env bash
# Closed-loop pilot: libero_10, 10 tasks x 5 episodes per config, 2 configs at a time on GPU 3.
cd /home/user_lerobot/lerobot
S=/tmp/claude-0/-home-user-lerobot/59bd1da8-1084-4062-93f8-2d132d68ded1/scratchpad
OUT=./eval_logs/quant
mkdir -p "$OUT"

run() {
  local name="$1" sched="$2"
  QSCHED="$sched" CUDA_VISIBLE_DEVICES=3,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    .venv/bin/python "$S/eval_quant.py" \
    --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
    --policy.n_action_steps=10 --policy.device=cuda:0 \
    --env.type=libero --env.task=libero_10 \
    --eval.batch_size=5 --eval.n_episodes=5 --seed=1000 \
    --output_dir="$OUT/$name" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) done $name: $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$name.log" | tail -1)"
}

run t2r "t2r*10" & run t1r "t1r*10" & wait
echo "ALL DONE"
