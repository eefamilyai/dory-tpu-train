#!/bin/bash
# TorchTPU launch for Dory 2.0 continued pretraining on a v6e-4 TPU VM (4 chips, single host).
# venv312 (python 3.12): torch 2.15.0+cpu, torch_tpu 0.3.0, jax 0.12.1, tokamax GDN-2 kernel.
# Usage: bash /workspace/code/torchtpu_run.sh [extra train_torchtpu.py args]
# Env overrides: SEQ, SEQ_MAX, SEQ_GROW, ACCUM, BATCH, HOURS, DEFER_AND_FUSE (0/1), DORY_PROFILER_PORT (default 9012)
set -e
V=${VTORCH:-$HOME/venv312/bin}
cd /workspace/code
if pgrep -f '^[^ ]*python[0-9.]* [^ ]*bin/torchrun --standalone' >/dev/null; then
  echo "torchrun already running"
  exit 1
fi
eval $($V/python -m torch.tpu.distributed | sed 's/^/export /')
echo "WORLD_SIZE=$WORLD_SIZE"
export TORCH_TPU_DEFER_AND_FUSE=${DEFER_AND_FUSE:-0}
export DORY_PROFILER_PORT=${DORY_PROFILER_PORT:-9012}
nohup $V/torchrun --standalone --nproc_per_node=$WORLD_SIZE train_torchtpu.py \
  --model /workspace/merged --out /workspace/out --resume-dir /workspace/out \
  --hours ${HOURS:-20} --seq ${SEQ:-1024} --seq-max ${SEQ_MAX:-1024} \
  --seq-grow-steps ${SEQ_GROW:-200} --accum ${ACCUM:-2} --batch ${BATCH:-1} --lr 2e-5 \
  --group-params 170e6 --rotate-steps 40 --export "$@" \
  > /workspace/torch_train.log 2>&1 < /dev/null &
echo "torch_tpu training started pid $!"
