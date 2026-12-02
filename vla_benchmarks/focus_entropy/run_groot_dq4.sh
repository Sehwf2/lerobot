#!/usr/bin/env bash
# Queue v4 for GR00T LIBERO arms (same settings as run_groot_dq.sh). Job list = file $OUT/queue4.txt ("<arm> <suite>" per
# line), consumed in order; a job whose eval_info.json exists or whose run is in progress is skipped.
# Slot policy per GPU: free (<= 1 GB) -> start; busy with one of OUR closed_groot_dq jobs -> wait for it;
# busy with a foreign job -> the slot stops (never squeeze in).
# usage: run_groot_dq2.sh 0 1 2 3
cd "$(dirname "$0")/../.." || exit 1
OUT=eval_logs/groot/libero
W4="rbcq1.75_c+keep1"; W2="rbcq1.75_c@2+keep1"
declare -A ARG=(
  [off4]="--dq off" [d5p]="--dq d5p" [cam4]="--dq cam4" [cam2]="--dq cam2" [v4p]="--dq v4p" [v3p]="--dq v3p" [tb35]="--dq tb --tb_log2d -3.5" [tb25]="--dq tb --tb_log2d -2.5"
  [ae_all4]="--dq off --qsched $W4" [ae_all2]="--dq off --qsched $W2" [ae_2224]="--dq off --qsched $W2,$W2,$W2,$W4"
  [a3_bf16]="--dq off --times 0,0.9,1 --qsched bf16,bf16" [a3_j2r4]="--dq off --times 0,0.9,1 --qsched $W2,$W4"
  [d5p_j2r4]="--dq d5p --times 0,0.9,1 --qsched $W2,$W4" [d5p_2224]="--dq d5p --qsched $W2,$W2,$W2,$W4"
)

own_on_gpu() {   # 0 if one of our python jobs holds GPU $1
  local uuid; uuid=$(nvidia-smi -i $1 --query-gpu=uuid --format=csv,noheader)
  nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$uuid" | awk -F', ' '{print $2}' |
    while read p; do ps -o args= -p $p 2>/dev/null | grep -q closed_groot_dq && echo yes; done | grep -q yes
}

run_slot() {
  local g=$1
  while true; do
    local mem; mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$mem" -gt 1000 ]; then
      if own_on_gpu $g; then sleep 60; continue; fi
      echo "$(date +%T) GPU $g has $mem MiB (foreign job), slot stops"; return
    fi
    local job; job=$(flock $OUT/.lock4 bash -c '
      while read a su; do o='$OUT'/$a/$su
        [ -z "$a" ] && continue
        if [ -f $o/eval_info.json ] || [ -f $o/.claimed ]; then continue; fi
        mkdir -p $o; touch $o/.claimed; echo "$a $su"; break
      done < '$OUT'/queue4.txt')
    [ -n "$job" ] || return
    set -- $job; local a=$1 su=$2 o=$OUT/$1/$2
    echo "$(date +%T) start $o on GPU $g"
    CUDA_VISIBLE_DEVICES=$([ "$g" = 0 ] && echo 0 || echo "$g,0") MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
      PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python vla_benchmarks/focus_entropy/closed_groot_dq.py \
      ${ARG[$a]} --policy.path=/home/user/data/VLA/VLA_MODELS/gr00t17_$su --policy.base_model_path=nvidia/GR00T-N1.7-3B \
      --policy.device=cuda:0 --rename_map='{"observation.images.image2": "observation.images.wrist_image"}' \
      --env.type=libero --env.task=$su --eval.batch_size=1 --eval.n_episodes=10 --seed=1000 --output_dir="$o" \
      > "$o/run.log" 2>&1
    echo "$(date +%T) end $o (exit $?, $(grep -c Traceback $o/run.log) tracebacks)"
  done
}
echo "$(date +%T) queue v4 on GPUs $*: $(grep -c . $OUT/queue4.txt) lines"
for g in "$@"; do run_slot $g & sleep 20; done
wait
echo "$(date +%T) all done"
