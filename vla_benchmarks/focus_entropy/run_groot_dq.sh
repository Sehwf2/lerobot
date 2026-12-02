#!/usr/bin/env bash
# GR00T N1.7 on LIBERO (4 suites x 10 tasks x 10 eps, seed 1000, noise reseeded per episode -> paired arms):
# VLM delta quant (closed_groot_dq.py --dq) x action-expert step-wise weight quant (--times / --qsched).
# One job per GPU (~18 GB each); a job starts only if its GPU holds <= 1 GB (no foreign job).
# usage: run_groot_dq.sh 0 1 2 3   -> eval_logs/groot/libero/<arm>/<suite>
cd "$(dirname "$0")/../.." || exit 1
OUT=eval_logs/groot/libero
mkdir -p $OUT
W4="rbcq1.75_c+keep1"; W2="rbcq1.75_c@2+keep1"
declare -A ARG=(
  [off4]="--dq off"
  [d5p]="--dq d5p"
  [ae_all4]="--dq off --qsched $W4"
  [ae_all2]="--dq off --qsched $W2"
  [ae_2224]="--dq off --qsched $W2,$W2,$W2,$W4"
  [a3_bf16]="--dq off --times 0,0.9,1 --qsched bf16,bf16"
  [a3_j2r4]="--dq off --times 0,0.9,1 --qsched $W2,$W4"
  [d5p_j2r4]="--dq d5p --times 0,0.9,1 --qsched $W2,$W4"
  [d5p_2224]="--dq d5p --qsched $W2,$W2,$W2,$W4"
)
ARMS=(${ARMS:-off4 d5p ae_all4 ae_all2 ae_2224 a3_bf16 a3_j2r4 d5p_j2r4 d5p_2224})
JOBS=()
for a in "${ARMS[@]}"; do for su in libero_spatial libero_object libero_goal libero_10; do JOBS+=("$a $su"); done; done

run_slot() {
  local g=$1
  while true; do
    local i; i=$(flock $OUT/.lock bash -c 'n=$(cat '$OUT'/.next); echo $((n+1)) > '$OUT'/.next; echo $n')
    [ "$i" -lt ${#JOBS[@]} ] || return
    set -- ${JOBS[$i]}; local a=$1 su=$2 o=$OUT/$1/$2
    local mem; mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$mem" -gt 1000 ]; then echo "$(date +%T) GPU $g has $mem MiB (foreign job?), slot stops; $o NOT run"; return; fi
    mkdir -p "$o"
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
[ -n "$JOIN" ] || echo 0 > $OUT/.next   # JOIN=1: add GPUs to a running queue
echo "$(date +%T) ${#JOBS[@]} jobs on GPUs $*"
for g in "$@"; do run_slot $g & sleep 20; done
wait
echo "$(date +%T) all done"
