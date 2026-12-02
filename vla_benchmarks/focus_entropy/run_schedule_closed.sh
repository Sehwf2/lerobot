#!/usr/bin/env bash
# Stage 1 of the schedule study (2026-11-04): always-1step and always-j09 closed loops, seed 4000, 10 tasks x 20 eps,
# on the GPUs given as arguments (each must be idle: memory.used <= 100 MiB, checked right before each launch).
# Tasks are split into 3 parts (per-task seeds don't depend on the split, so scenes match closed_seed4000/always2);
# every (schedule, part) is one process, two processes per GPU. Then a paired summary against always2.
cd "$(dirname "$0")/../.."
OUT=eval_logs/focus_entropy/schedule_seed4000
PARTS=("OpenDrawer,OpenStandMixerHead,PickPlaceDrawerToCounter,PickPlaceToasterToCounter"
       "TurnOnElectricKettle,CoffeeSetupMug,OpenCabinet"
       "PickPlaceSinkToCounter,CloseBlenderLid,PickPlaceCounterToCabinet")
GPUS=("$@")
[ ${#GPUS[@]} -eq 3 ] || { echo "need 3 GPUs"; exit 1; }
for p in 0 1 2; do
  g=${GPUS[$p]}
  mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
  [ "$mem" -le 100 ] || { echo "GPU $g busy ($mem MiB), not launching part $p"; continue; }
  for s in 1step j09; do
    o=$OUT/$s/part$p; mkdir -p "$o"
    vis=$g,0; [ "$g" = 0 ] && vis=0,1     # "0,0" is an invalid device list (torch falls back to CPU)
    CUDA_VISIBLE_DEVICES=$vis MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 setsid nohup vla_benchmarks/robocasa/.venv/bin/python \
      vla_benchmarks/focus_entropy/closed_schedule.py --schedule $s --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa \
      --policy.compile_model=false --policy.device=cuda:0 --env.type=robocasa --env.task=${PARTS[$p]} \
      "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 --eval.n_episodes=20 \
      --eval.use_async_envs=false --seed=4000 --output_dir="$o" > "$o/run.log" 2>&1 &
    echo "$(date +%F' '%T) launched $s part$p on GPU $g"
    sleep 15
  done
done
sleep 300
grep -c Traceback $OUT/*/part*/run.log
while ps -eo args | grep -q "^vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_schedule"; do sleep 120; done
echo "$(date +%F' '%T) all finished; $(grep oom_kill /sys/fs/cgroup/memory.events | head -1)"
python3 - <<'EOF'
import json, glob
from math import comb
E = 'eval_logs/focus_entropy'
arms = {'always 2step (base)': f'{E}/closed_seed4000/always2', 'always 1step': f'{E}/schedule_seed4000/1step',
        'always j09 [1,.9,0]': f'{E}/schedule_seed4000/j09', '(ref) always 10step': f'{E}/closed_seed4000/always10'}
res = {}
for n, d in arms.items():
    s = {}
    for f in glob.glob(f'{d}/**/eval_info.json', recursive=True):
        for t in json.load(open(f))['per_task']:
            for i, x in enumerate(t['metrics']['successes']):
                s[(t['task_group'], i)] = bool(x)
    res[n] = s
    print(f'{n:24s} SR {sum(s.values())}/{len(s)} = {100 * sum(s.values()) / max(len(s), 1):.1f}%')
b = res['always 2step (base)']
for n, s in res.items():
    if n.startswith('always 2') or not s:
        continue
    k = set(s) & set(b)
    x = sum(s[i] and not b[i] for i in k); y = sum(b[i] and not s[i] for i in k); m = x + y
    p = min(1, 2 * sum(comb(m, i) for i in range(min(x, y) + 1)) / 2 ** m) if m else 1
    print(f'  {n} vs base: only arm {x}, only base {y}, sign test p={p:.3f}')
print('per task: ' + ' | '.join(res))
for t in sorted({t for s in res.values() for t, _ in s}):
    print(f'  {t:28s} ' + ' '.join(f'{sum(v for (tt, _), v in s.items() if tt == t):3d}' for s in res.values()))
EOF
