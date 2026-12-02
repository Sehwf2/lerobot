#!/usr/bin/env bash
# Wait for any GPU (prefer 2,3,1,0) with >=16 GB free, then run the given script on it.
cd /home/user_lerobot/lerobot
SCRIPT="$1"; LOG="$2"
while :; do
  for g in 2 3 1 0; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
    if [ "$free" -ge ${NEED:-16000} ]; then break 2; fi
  done
  sleep 30
done
echo "$(date +%T) start on GPU $g (free ${free} MiB)"
CUDA_VISIBLE_DEVICES=$g,0 MUJOCO_EGL_DEVICE_ID=0 MUJOCO_GL=egl PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python $SCRIPT > "$LOG" 2>&1
echo "$(date +%T) exit $? on GPU $g"
