#!/usr/bin/env bash
# Like run_vlabench_quant.sh but with free task shards, to spread one schedule over many GPUs.
# Launches every listed job on ONE gpu, only if that gpu is empty.
# usage: run_vlabench_quant_tasks.sh <gpu> <episodes_per_task> <noise_seed> <name> <tag>=<task,task,...> [...]
# Output: eval_logs/vlabench/quant/<name>/noise<seed>_<tag>/  (tag must not contain "_")
cd /home/user_lerobot/lerobot || exit 1
GPU=$1; EPS=$2; NS=$3; NAME=$4; shift 4
declare -A Q=(
  [bf16]="bf16*10"
  [all4]="rbcq1.75_4c*10"
  [all2]="rbcq1.75_2c*10"
  [late]="rbcq1.75_2c*9,rbcq1.75_4c*1"
  [early]="rbcq1.75_4c*1,rbcq1.75_2c*9"
  [nvfp4]="nvfp4*10"
  [keep1]="rbcq1.75_c+keep1*10"
)
[ -n "${Q[$NAME]}" ] || { echo "bad name $NAME"; exit 1; }
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
if [ "$USED" -gt 100 ]; then echo "GPU $GPU not empty (${USED} MiB) -> nothing launched"; exit 1; fi
for job in "$@"; do
  TAG=${job%%=*}; TASKS=${job#*=}
  OUT=eval_logs/vlabench/quant/$NAME/noise${NS}_$TAG
  mkdir -p "$OUT"
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    nohup setsid vla_benchmarks/vlabench/.venv/bin/python vla_benchmarks/quant_scripts/vlabench_quant.py \
    --qsched "${Q[$NAME]}" --phase test --mode base --nfe 10 --noise_seed "$NS" --episodes "$EPS" \
    --tasks "$TASKS" --out "$OUT" > "$OUT/run.log" 2>&1 &
  echo "$(date '+%F %T') launched $NAME $TAG ($TASKS) noise$NS on GPU $GPU (pid $!)"
  sleep 20
done
