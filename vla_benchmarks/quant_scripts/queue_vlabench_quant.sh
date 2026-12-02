#!/usr/bin/env bash
# Waits until some GPU is completely empty (memory.used <= 100 MiB on two checks 60 s apart), then launches the
# given jobs there with run_vlabench_quant.sh (which re-checks emptiness itself). Never shares a GPU.
# usage: queue_vlabench_quant.sh <episodes> <noise_seed> <name>:<shard> [...]
cd /home/user_lerobot/lerobot || exit 1
sleep 600   # let the jobs that were just launched occupy their GPUs first
while true; do
  for G in 1 2 3 0; do
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
    if [ "$U" -le 100 ]; then
      sleep 60
      U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i $G)
      if [ "$U" -le 100 ]; then
        echo "$(date '+%F %T') queue: GPU $G empty -> launching $*"
        bash vla_benchmarks/quant_scripts/run_vlabench_quant.sh "$G" "$@" && exit 0
      fi
    fi
  done
  sleep 120
done
