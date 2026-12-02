#!/usr/bin/env bash
# Launches prune_shadow.py jobs on ONE gpu, only if that gpu is empty.
# usage: run_prune_shadow.sh <gpu> <episodes_per_task> <root_name> <tag>=<task,task,...> [...]
# Output: eval_logs/vlabench/<root_name>/<tag>/ (prune_shadow.npz, jsonl, run.log)
cd /home/user_lerobot/lerobot || exit 1
GPU=$1; EPS=$2; ROOT=$3; shift 3
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
if [ "$USED" -gt 100 ]; then echo "GPU $GPU not empty (${USED} MiB) -> nothing launched"; exit 1; fi
for job in "$@"; do
  TAG=${job%%=*}; TASKS=${job#*=}
  OUT=eval_logs/vlabench/$ROOT/$TAG
  mkdir -p "$OUT"
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    nohup setsid vla_benchmarks/vlabench/.venv/bin/python vla_benchmarks/token_prune/prune_shadow.py \
    --phase test --mode base --nfe 10 --noise_seed 0 --episodes "$EPS" --tasks "$TASKS" --out "$OUT" \
    > "$OUT/run.log" 2>&1 &
  echo "$(date '+%F %T') launched $ROOT $TAG ($TASKS) on GPU $GPU (pid $!)"
  sleep 20
done
