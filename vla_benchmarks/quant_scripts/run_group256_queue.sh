#!/usr/bin/env bash
# Group-wise (g=256) configs, after the g=128 queue has launched its last job; keep at most 2 eval runs on GPU 3 at a time.
cd /home/user_lerobot/lerobot
S=/tmp/claude-0/-home-user-lerobot/59bd1da8-1084-4062-93f8-2d132d68ded1/scratchpad
OUT=./eval_logs/quant3
running() { ps -eo args | grep -c "bin/python .*[e]val_quant[.]py"; }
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
until grep -q "start asym3_g128" /tmp/claude-0/-home-user-lerobot/59bd1da8-1084-4062-93f8-2d132d68ded1/tasks/bwfzpuc0i.output; do sleep 30; done
for job in "bcq2_g256:bcq2g256*10" "asym2_g256:asym2g256*10" "asym3_g256:asym3g256*10"; do
  until [ "$(running)" -lt 2 ]; do sleep 30; done
  sleep 60
  until [ "$(running)" -lt 2 ]; do sleep 30; done
  echo "$(date +%T) start ${job%%:*}"
  run "${job%%:*}" "${job#*:}" &
  sleep 120
done
wait
echo "ALL DONE"
