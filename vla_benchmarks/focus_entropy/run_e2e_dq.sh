#!/usr/bin/env bash
# End-to-end: frame-delta-quantized vision+VLM (closed_vlm_dq.py, <= 4-bit delta) + A3 2-step expert with Jump 2-bit / Refine 4-bit weights; RoboCasa seed 4000, 10 tasks x 10 eps per arm.
# 4 arms x 3 task parts = 12 jobs, 2 slots per GPU on the GPUs given as args. A slot launches its next job only after
# its previous job exited and only if that GPU holds <= 15 GB (= at most our other slot's job, no foreign job).
cd "$(dirname "$0")/../.."
OUT=${OUT:-eval_logs/e2e_dq}
PARTS=("OpenDrawer,OpenStandMixerHead,PickPlaceDrawerToCounter,PickPlaceToasterToCounter"
       "TurnOnElectricKettle,CoffeeSetupMug,OpenCabinet"
       "PickPlaceSinkToCounter,CloseBlenderLid,PickPlaceCounterToCabinet")
ARMS=(${ARMS:-a8 d4g d4a d2a})
AE="rbcq1.75_c@2+keep1,rbcq1.75_c+keep1"   # action expert: Jump 2-bit / Refine 4-bit (+ top-1% kept)
JOBS=()
for p in 0 1 2; do for a in "${ARMS[@]}"; do JOBS+=("$a:$p"); done; done
GPUS=("$@"); SLOTS=(); for g in "${GPUS[@]}"; do SLOTS+=("$g" "$g"); done
next=0
run_slot() {   # $1 = gpu; pulls jobs from a shared counter file
  local g=$1
  while true; do
    local i; i=$(flock $OUT/.lock bash -c 'n=$(cat '$OUT'/.next); echo $((n+1)) > '$OUT'/.next; echo $n')
    [ "$i" -lt ${#JOBS[@]} ] || return
    local a=${JOBS[$i]%:*} p=${JOBS[$i]#*:}
    local mem; mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$mem" -gt 19000 ]; then echo "$(date +%T) GPU $g has $mem MiB (foreign job?), slot stops; job $a part$p NOT run"; return; fi
    local o=$OUT/$a/part$p; mkdir -p $o
    echo "$(date +%T) start $a part$p on GPU $g"
    CUDA_VISIBLE_DEVICES=$([ "$g" = 0 ] && echo 0 || echo $g,0) MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 vla_benchmarks/robocasa/.venv/bin/python \
      vla_benchmarks/focus_entropy/closed_vlm_dq.py --dq $a --qsched "$AE" \
      --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
      --env.type=robocasa --env.task=${PARTS[$p]} "--env.obj_registries=[objaverse,aigen,lightwheel]" \
      --eval.batch_size=1 --eval.n_episodes=10 --eval.use_async_envs=false --seed=4000 --output_dir=$o > $o/run.log 2>&1
    echo "$(date +%T) end $a part$p (exit $?, $(grep -c Traceback $o/run.log) tracebacks)"
  done
}
mkdir -p $OUT; echo 0 > $OUT/.next
for s in "${SLOTS[@]}"; do run_slot $s & sleep 30; done
wait
echo "$(date +%T) all done; $(grep oom_kill /sys/fs/cgroup/memory.events)"
