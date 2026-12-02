#!/usr/bin/env bash
# Re-run the int2 shift configs on GPUs 2-3 only (GPU 1 released); at most 2 eval runs per GPU.
cd /home/user_lerobot/lerobot
D=./vla_benchmarks/quant_scripts
OUT=./eval_logs/quant4
on_gpu() { local n=0; for p in $(pgrep -f "bin/python .*eval_quant[.]py"); do tr '\0' '\n' < /proc/$p/environ 2>/dev/null | grep -qx "CUDA_VISIBLE_DEVICES=$1,0" && n=$((n+1)); done; echo $n; }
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
for job in "shift4to2_channel:sh4to2c*10" "shift4to2_g256:sh4to2g256*10"; do
  while :; do
    for g in 2 3; do [ "$(on_gpu $g)" -lt 2 ] && break 2; done
    sleep 30
  done
  echo "$(date +%T) start ${job%%:*} on GPU $g"
  run "$g" "${job%%:*}" "${job#*:}" &
  sleep 120
done
wait
echo "ALL DONE"
