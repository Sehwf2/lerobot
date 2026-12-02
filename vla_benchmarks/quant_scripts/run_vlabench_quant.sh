#!/usr/bin/env bash
# VLABench step-wise weight precision, closed loop. Launches every listed job on ONE gpu, only if that gpu is empty.
# usage: run_vlabench_quant.sh <gpu> <episodes> <noise_seed> <name>:<shard> [<name>:<shard> ...]
#   shard A = first 5 paper tasks, B = last 5, ALL = all 10
# Output: eval_logs/vlabench/quant/<name>/noise<seed>_<shard>/test_base_nfe10_noise<seed>.jsonl (+ run.log)
cd /home/user_lerobot/lerobot || exit 1
GPU=$1; EPS=$2; NS=$3; shift 3
declare -A Q=(
  [bf16]="bf16*10"
  [all4]="rbcq1.75_4c*10"
  [all2]="rbcq1.75_2c*10"
  [late]="rbcq1.75_2c*9,rbcq1.75_4c*1"
  [early]="rbcq1.75_4c*1,rbcq1.75_2c*9"
)
declare -A T=(
  [A]="add_condiment,insert_flower,select_book,select_chemistry_tube,select_drink"
  [B]="select_fruit,select_mahjong,select_painting,select_poker,select_toy"
  [ALL]="add_condiment,insert_flower,select_book,select_chemistry_tube,select_drink,select_fruit,select_mahjong,select_painting,select_poker,select_toy"
)
USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU")
if [ "$USED" -gt 100 ]; then echo "GPU $GPU not empty (${USED} MiB) -> nothing launched"; exit 1; fi
for job in "$@"; do
  NAME=${job%%:*}; SH=${job##*:}
  [ -n "${Q[$NAME]}" ] && [ -n "${T[$SH]}" ] || { echo "bad job $job"; exit 1; }
  OUT=eval_logs/vlabench/quant/$NAME/noise${NS}_$SH
  mkdir -p "$OUT"
  CUDA_VISIBLE_DEVICES=$GPU MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    nohup setsid vla_benchmarks/vlabench/.venv/bin/python vla_benchmarks/quant_scripts/vlabench_quant.py \
    --qsched "${Q[$NAME]}" --phase test --mode base --nfe 10 --noise_seed "$NS" --episodes "$EPS" \
    --tasks "${T[$SH]}" --out "$OUT" > "$OUT/run.log" 2>&1 &
  echo "$(date '+%F %T') launched $NAME $SH noise$NS on GPU $GPU (pid $!)"
  sleep 20
done
