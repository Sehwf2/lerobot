#!/usr/bin/env bash
# Experiment 3 launcher (user request 2026-11-03: start when GPUs 2 and 3 are free, use only those two).
# Polls every 60 s; a GPU counts as free when memory.used <= 100 MiB and the host has >= 50 GB free RAM.
# GPU 2 -> arms slow + avg4 (one process each), GPU 3 -> arm ten. Then waits for all arms and writes a summary.
cd "$(dirname "$0")/../.."
OUT=eval_logs/focus_entropy/grasp_seed4000
TASKS="OpenDrawer,OpenStandMixerHead,PickPlaceDrawerToCounter,PickPlaceToasterToCounter,TurnOnElectricKettle,CoffeeSetupMug,OpenCabinet,PickPlaceSinkToCounter,CloseBlenderLid,PickPlaceCounterToCabinet"
declare -A ARMS=([2]="slow avg4" [3]="ten")
declare -A DONE=()
launch() {  # launch <gpu> <mode>
  local g=$1 m=$2 o=$OUT/$2
  mkdir -p "$o"
  CUDA_VISIBLE_DEVICES=$g,0 MUJOCO_GL=egl MUJOCO_EGL_DEVICE_ID=0 setsid nohup vla_benchmarks/robocasa/.venv/bin/python \
    vla_benchmarks/focus_entropy/closed_grasp.py --grasp_mode "$m" --policy.path=/home/user/data/VLA/VLA_MODELS/pi05_robocasa \
    --policy.compile_model=false --policy.device=cuda:0 --env.type=robocasa --env.task=$TASKS \
    "--env.obj_registries=[objaverse,aigen,lightwheel]" --eval.batch_size=1 --eval.n_episodes=20 \
    --eval.use_async_envs=false --seed=4000 --output_dir="$o" > "$o/run.log" 2>&1 &
  echo "$(date +%F' '%T) launched $m on GPU $g"
}
while [ ${#DONE[@]} -lt 2 ]; do
  for g in 2 3; do
    [ -n "${DONE[$g]}" ] && continue
    mem=$(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits)
    ram=$(free -g | awk '/Mem:/{print $7}')
    if [ "$mem" -le 100 ] && [ "$ram" -ge 50 ]; then
      for m in ${ARMS[$g]}; do launch $g $m; sleep 20; done
      DONE[$g]=1
    fi
  done
  [ ${#DONE[@]} -lt 2 ] && sleep 60
done
sleep 240
grep -c Traceback $OUT/*/run.log
while [ "$(ps -eo args | grep -c '^vla_benchmarks/robocasa/.venv/bin/python vla_benchmarks/focus_entropy/closed_grasp')" -gt 0 ]; do sleep 120; done
echo "$(date +%F' '%T) all arms finished; oom_kill: $(grep oom_kill /sys/fs/cgroup/memory.events | head -1)"
python3 - <<'EOF'
import json, glob, os
import numpy as np
from math import comb
E = 'eval_logs/focus_entropy'
arms = {'base: always 2 step (closed_seed4000)': f'{E}/closed_seed4000/always2'}
for a in ('slow', 'avg4', 'ten'):
    arms[f'grasp chunks -> {a}'] = f'{E}/grasp_seed4000/{a}'
res = {}
for name, d in arms.items():
    s = {}
    for f in glob.glob(f'{d}/**/eval_info.json', recursive=True):
        for t in json.load(open(f))['per_task']:
            for i, x in enumerate(t['metrics']['successes']):
                s[(t['task_group'], i)] = bool(x)
    res[name] = s
    gl = [np.load(f) for f in glob.glob(f'{d}/**/grasp_log.npz', recursive=True)]
    gfrac = f", grasp chunks {np.concatenate([g['grasp'] for g in gl]).mean():.1%}" if gl else ''
    k, n = sum(s.values()), max(len(s), 1)
    print(f'{name:40s} SR {k}/{len(s)} = {100 * k / n:.1f}%{gfrac}')
base = 'base: always 2 step (closed_seed4000)'
for name in res:
    if name == base or not res[name]:
        continue
    keys = sorted(set(res[name]) & set(res[base]))
    b = sum(res[name][k] and not res[base][k] for k in keys); c = sum(res[base][k] and not res[name][k] for k in keys); m = b + c
    p = min(1, 2 * sum(comb(m, i) for i in range(min(b, c) + 1)) / 2 ** m) if m else 1
    print(f'  {name} vs base: only arm {b}, only base {c}, sign test p={p:.3f}')
tasks = sorted({t for s in res.values() for t, _ in s})
print('per task: ' + ' | '.join(n.split(': ')[-1] if ':' in n else n for n in res))
for t in tasks:
    print(f'  {t:28s} ' + ' '.join(f'{sum(v for (tt, _), v in s.items() if tt == t):2d}' for s in res.values()))
EOF
