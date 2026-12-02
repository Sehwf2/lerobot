#!/usr/bin/env bash
cd /home/user_lerobot/lerobot
S=/tmp/claude-0/-home-user-lerobot/59bd1da8-1084-4062-93f8-2d132d68ded1/scratchpad
OUT=./eval_logs/quant2
while kill -0 930100 2>/dev/null || kill -0 933598 2>/dev/null; do sleep 30; done
for n in adaptive_w20 uniform_2bit; do
  echo "$(date +%T) round1 $n: $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' $OUT/$n.log | tail -1) $(cat $OUT/$n.stats.json 2>/dev/null | tr -d '\n ')"
done
P=$(python3 -c "import json; print(round(json.load(open('$OUT/adaptive_w20.stats.json'))['high_fraction'], 3))")
echo "$(date +%T) round 2 start (random p=$P)"
run() {
  local name="$1" sched="$2"
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True QSCHED="$sched" QLOG="$OUT/$name.stats.json" \
    CUDA_VISIBLE_DEVICES=3,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    .venv/bin/python "$S/eval_quant.py" \
    --policy.path=./vla_models/pi05_libero_finetuned --policy.compile_model=false \
    --policy.n_action_steps=10 --policy.device=cuda:0 \
    --env.type=libero --env.task=libero_10 \
    --eval.batch_size=1 --eval.n_episodes=20 --seed=1000 \
    --output_dir="$OUT/$name" > "$OUT/$name.log" 2>&1
  echo "$(date +%T) done $name: $(grep -o 'Success rate [0-9.]*% ([0-9]*/[0-9]* episodes' "$OUT/$name.log" | tail -1) $(cat "$OUT/$name.stats.json" 2>/dev/null | tr -d '\n ')"
}
run random_p "random:t2r:t4r:$P" & sleep 90; run uniform_3bit "t3r*10" & wait
echo "ALL DONE"
