#!/usr/bin/env bash
# Per-channel BCQ vs uniform asymmetric, libero_10, 10 tasks x 20 eps, batch 1, GPU 3.
cd /home/user_lerobot/lerobot
S=/tmp/claude-0/-home-user-lerobot/59bd1da8-1084-4062-93f8-2d132d68ded1/scratchpad
OUT=./eval_logs/quant3
mkdir -p "$OUT"
run() {
  local name="$1" sched="$2"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QSCHED="$sched" CUDA_VISIBLE_DEVICES=3,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    .venv/bin/python "$S/eval_quant.py" \
    --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
    --policy.n_action_steps=10 --policy.device=cuda:0 \
    --env.type=libero --env.task=libero_10 \
    --eval.batch_size=1 --eval.n_episodes=20 --seed=1000 \
    --output_dir="$OUT/$name" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) done $name: $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$name.log" | tail -1) $(grep -c Traceback "$OUT/$name.log") tracebacks"
}
echo "$(date +%T) start"
run bcq2_channel "bcqz2c*10" & sleep 90; run asym3_channel "asym3c*10" & wait
run asym2_channel "asym2c*10"
echo "ALL DONE"
