#!/usr/bin/env bash
cd /home/user_lerobot/lerobot
S=/tmp/claude-0/-home-user-lerobot/59bd1da8-1084-4062-93f8-2d132d68ded1/scratchpad
A=eval_logs/quant/analysis
ENV="CUDA_VISIBLE_DEVICES=3,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl"
for q in t2r bf16; do
  env QSCHED="$q*10" CUDA_VISIBLE_DEVICES=3,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
    .venv/bin/python $S/record_multi.py libero_10 3,4,8,9 1000 3 $A/multi_$q 2>&1 | grep -E "^\[record\]|Traceback|Error" &
done
wait
env CUDA_VISIBLE_DEVICES=3,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl \
  .venv/bin/python $S/phase_sensitivity.py libero_10 0,1,2,3,4,5,6,7,8,9 2 $A/phase_sensitivity.npz 2>&1 | grep -E "^\[phase\]|Traceback|Error"
echo ALL DONE
