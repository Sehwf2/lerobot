#!/usr/bin/env bash
# Nested prog BCQ (g256) at 4 and 3 bits; GPUs 2-3 only. 2-bit equals bcq2_g256 (quant3), not re-run.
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
run 2 prog4_g256 "prog4g256*10" &
sleep 60
run 3 prog3_g256 "prog3g256*10" &
wait
echo "ALL DONE"
