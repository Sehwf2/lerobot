#!/usr/bin/env bash
# bf16 baseline, libero_10, 20 eps/task, seed 1000 — split by task across GPUs 1-3.
cd /home/user_lerobot/lerobot
D=./vla_benchmarks/quant_scripts
OUT=./eval_logs/quant3
run() {
  local gpu="$1" ids="$2" name="bf16_t$(echo $2 | tr -d '[] ' | tr , _)"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QSCHED="bf16*10" CUDA_VISIBLE_DEVICES=$gpu,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    .venv/bin/python "$D/eval_quant.py" \
    --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
    --policy.n_action_steps=10 --policy.device=cuda:0 \
    --env.type=libero --env.task=libero_10 --env.task_ids="$ids" \
    --eval.batch_size=1 --eval.n_episodes=20 --seed=1000 \
    --output_dir="$OUT/$name" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) done $name (GPU $gpu): $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$name.log" | tail -1) $(grep -c Traceback "$OUT/$name.log") tracebacks"
}
echo "$(date +%T) start"
run 1 "[0,1,2,3]" & run 2 "[4,5,6]" & run 3 "[7,8,9]" & wait
echo "ALL DONE"
