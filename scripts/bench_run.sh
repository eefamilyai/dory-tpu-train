#!/bin/bash
# One benchmark run on all 4 chips; training must be stopped first. No saves: the real
# /workspace/out/trainer_state.pt is only read (resume point), never written.
#   bash scripts/bench_run.sh NAME STEPS LOOPS GROUP BATCH ACCUM [VAR=value ...]
#   e.g. bash scripts/bench_run.sh A 300 2 rot 2 1
#        bash scripts/bench_run.sh GF 300 2 rot 2 1 DORY_GC=50 DORY_FROZEN_CACHE=1
# LOOPS fixes the loop count, GROUP=rot rotates layer groups as in training (or a group index).
# Records: $B/out_NAME/train_log.jsonl (with wall time); compare with tools/bench_cmp.py.
# Every run resumes from the same save, so runs see the same steps, data and groups.
set -u
HERE_DIR=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_proc.sh"
NAME=$1; STEPS=$2; LOOPS=$3; GROUP=$4; BATCH=$5; ACCUM=$6; shift 6
B=${BENCH_DIR:-/tmp/dory/bench}
V=${VTORCH:-$HOME/venv312/bin}
mkdir -p $B/out_$NAME
# Without a token, anonymous Hub streaming got rate-limited and stalled a run for minutes.
[ -n "${HF_TOKEN:-}" ] || [ -s "$HOME/.cache/huggingface/token" ] || { echo "no Hugging Face token: timings would be wrong"; exit 1; }
trainer_running && { echo "training is running; not benchmarking"; exit 1; }
cd /workspace/code
eval $($V/python -m torch.tpu.distributed | sed 's/^/export /')
export TORCH_TPU_DEFER_AND_FUSE=1 DORY_PROFILER_PORT=${DORY_PROFILER_PORT:-9012}
env DORY_MIX=v2 DORY_FRESH_DATA=1 DORY_GDN_GROUPED=1 DORY_GDN_CHUNK=128 DORY_GDN_CFG=two_pass_bf16=1 DORY_GDN_DTYPE=bf16 \
    DORY_BENCH_STEPS=$STEPS DORY_BENCH_LOOPS=$LOOPS DORY_BENCH_GROUP=$GROUP "$@" \
  timeout 2400 $V/torchrun --standalone --nproc_per_node=$WORLD_SIZE train_torchtpu.py \
  --model /workspace/merged --out $B/out_$NAME --resume-dir /workspace/out \
  --hours 3 --seq 1024 --seq-max 1024 --accum $ACCUM --batch $BATCH --lr 2e-5 \
  --group-params 170e6 --rotate-steps 40 --log-every 10 > $B/bench_$NAME.log 2>&1 < /dev/null
echo "rc $?"
$V/python "$HERE_DIR/../tools/bench_cmp.py" $NAME
