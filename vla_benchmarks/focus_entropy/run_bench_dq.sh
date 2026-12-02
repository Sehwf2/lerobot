#!/usr/bin/env bash
# VLM frame-delta statistics / accuracy across benchmarks (closed_vlm_dq.py; action expert = checkpoint's own bf16 10-step).
# Stage 1 (native replanning): LIBERO spatial/object/goal/10 (replan 10), VLABench (replan 10), RoboCasa (replan 50, d8 only).
# Stage 2 (replanning gap): LIBERO-10 with n_action_steps 5 / 25 / 50 (10 comes from stage 1).
# Arms: off (bf16 reference) | d8 (near-lossless 9-bit delta: measures the natural delta) | d5p (5-bit delta, 2^k step).
# Job queue with 2 slots per GPU on the GPUs given as args; a slot launches only if its GPU holds <= 19 GB (no foreign job).
# usage: run_bench_dq.sh 0 1 2 3      -> eval_logs/bench_dq/<bench>/<arm>/..., driver log eval_logs/bench_dq/driver.log
cd "$(dirname "$0")/../.." || exit 1
OUT=eval_logs/bench_dq
mkdir -p $OUT
DQ=vla_benchmarks/focus_entropy/closed_vlm_dq.py
VSH=("add_condiment,insert_flower,select_book" "select_chemistry_tube,select_drink,select_fruit"
     "select_mahjong,select_painting" "select_poker,select_toy")
RC=("OpenDrawer,OpenStandMixerHead,PickPlaceDrawerToCounter,PickPlaceToasterToCounter"
    "TurnOnElectricKettle,CoffeeSetupMug,OpenCabinet" "PickPlaceSinkToCounter,CloseBlenderLid,PickPlaceCounterToCabinet")
JOBS=()   # "<outdir>|<kind>|<args>"
for a in off d8 d5p; do for s in 0 1 2 3; do JOBS+=("$OUT/vlabench/$a/s$s|vla|$a ${VSH[$s]}"); done; done
for p in 0 1 2; do JOBS+=("$OUT/robocasa/d8/part$p|rc|d8 ${RC[$p]}"); done
for a in off d8 d5p; do for g in 5 25 50; do JOBS+=("$OUT/libero_10_gap$g/$a|lib|$a libero_10 $g"); done; done
for a in off d8 d5p; do for su in libero_spatial libero_object libero_goal libero_10; do
  JOBS+=("$OUT/${su}/$a|lib|$a $su 10"); done; done

run_job() {   # $1 gpu, $2 job
  local g=$1 o=${2%%|*} rest=${2#*|}; local kind=${rest%%|*} args=${rest#*|}
  set -- $args; local a=$1
  mkdir -p "$o"
  local CV; CV=$([ "$g" = 0 ] && echo 0 || echo "$g,0")
  case $kind in
    vla) VDQ_BASE=vlabench CUDA_VISIBLE_DEVICES=$g MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
         PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True vla_benchmarks/vlabench/.venv/bin/python $DQ --dq $a \
         --phase test --mode base --nfe 10 --noise_seed 0 --episodes 20 --tasks "$2" --out "$o" > "$o/run.log" 2>&1 ;;
    rc)  A3Q_DISABLE=euler,bank VDQ_BASE=a3 CUDA_VISIBLE_DEVICES=$CV MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
         vla_benchmarks/robocasa/.venv/bin/python $DQ --dq $a \
         --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa --policy.compile_model=false --policy.device=cuda:0 \
         --env.type=robocasa --env.task="$2" "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 \
         --eval.n_episodes=10 --eval.use_async_envs=false --seed=4000 --output_dir="$o" > "$o/run.log" 2>&1 ;;
    lib) VDQ_BASE=plain CUDA_VISIBLE_DEVICES=$CV MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 \
         PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True .venv/bin/python $DQ --dq $a \
         --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false --policy.n_action_steps=$3 \
         --policy.device=cuda:0 --env.type=libero --env.task=$2 --eval.batch_size=1 --eval.n_episodes=10 --seed=1000 \
         --output_dir="$o" > "$o/run.log" 2>&1 ;;
  esac
}

run_slot() {
  local g=$1
  while true; do
    local i; i=$(flock $OUT/.lock bash -c 'n=$(cat '$OUT'/.next); echo $((n+1)) > '$OUT'/.next; echo $n')
    [ "$i" -lt ${#JOBS[@]} ] || return
    local j=${JOBS[$i]} o=${JOBS[$i]%%|*}
    local mem; mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    if [ "$mem" -gt 19000 ]; then echo "$(date +%T) GPU $g has $mem MiB (foreign job?), slot stops; $o NOT run"; return; fi
    echo "$(date +%T) start $o on GPU $g"
    run_job $g "$j"
    echo "$(date +%T) end $o (exit $?, $(grep -c Traceback $o/run.log) tracebacks)"
  done
}
echo 0 > $OUT/.next
echo "$(date +%T) ${#JOBS[@]} jobs on GPUs $*"
for g in "$@"; do run_slot $g & sleep 30; done
for g in "$@"; do run_slot $g & sleep 30; done
wait
echo "$(date +%T) all done; $(grep oom_kill /sys/fs/cgroup/memory.events)"
