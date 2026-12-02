#!/usr/bin/env bash
# Trajectory-logging closed loops (2-step [1, .1, 0] vs 10 uniform steps), started on the first GPU that becomes idle
# (user request 2026-11-05). Polls all 4 GPUs every 60 s; a GPU is idle when memory.used <= 100 MiB, re-checked right
# before launch; both arms go on that one GPU. Needs >= 50 GB free RAM. Then waits for both and prints the outcome.
cd "$(dirname "$0")/../.."
OUT=eval_logs/focus_entropy/traj_seed4000
T=OpenDrawer,OpenStandMixerHead,PickPlaceDrawerToCounter,PickPlaceToasterToCounter,TurnOnElectricKettle,CoffeeSetupMug,OpenCabinet,PickPlaceSinkToCounter,CloseBlenderLid,PickPlaceCounterToCabinet
G=""
while [ -z "$G" ]; do
  for g in 0 1 2 3; do
    mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    ram=$(free -g | awk '/Mem:/{print $7}')
    if [ "$mem" -le 100 ] && [ "$ram" -ge 50 ]; then G=$g; break; fi
  done
  [ -z "$G" ] && sleep 60
done
vis=$G,0; [ "$G" = 0 ] && vis=0,1     # "0,0" is an invalid device list (torch falls back to CPU)
for s in s2_01 uni10; do
  mem=$(nvidia-smi -i $G --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$s" = s2_01 ] && [ "$mem" -gt 100 ] && { echo "$(date +%F' '%T) GPU $G taken before launch; giving up"; exit 1; }
  o=$OUT/$s; mkdir -p "$o"
  CUDA_VISIBLE_DEVICES=$vis MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 setsid nohup vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/closed_traj.py --schedule $s --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa \
    --policy.compile_model=false --policy.device=cuda:0 --env.type=robocasa --env.task=$T \
    "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 --eval.n_episodes=10 \
    --eval.use_async_envs=false --seed=4000 --output_dir="$o" > "$o/run.log" 2>&1 &
  echo "$(date +%F' '%T) launched $s on GPU $G (CUDA_VISIBLE_DEVICES=$vis)"
  sleep 20
done
sleep 240
grep -c -e Traceback -e "Switching to 'cpu'" $OUT/*/run.log
while ps -eo args | grep -q "^vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_traj"; do sleep 120; done
echo "$(date +%F' '%T) both finished"
for s in s2_01 uni10; do
  python3 -c "
import json; d = json.load(open('$OUT/$s/eval_info.json'))
s = [bool(x) for t in d['per_task'] for x in t['metrics']['successes']]
print('$s', 'SR', sum(s), '/', len(s))" 2>&1
  grep "\[traj\] saved" $OUT/$s/run.log
done
