#!/bin/bash
# Start (or resume) training with the pure-JAX trainer on all 4 chips. The JAX twin of
# scripts/launch.sh: same out folder, log file and save format, so stop_at_save.sh, quiz_guard.sh and
# export.sh work unchanged. Resumes from $OUT/trainer_state.pt; without one it starts from $MODEL
# (the released model).
#   bash jaxtrain/launch.sh [extra train.py args]     e.g. --data synthetic (speed, no data pipeline)
# DORY_FEED_MEM_GB (64) caps the memory of each data process (normal use is about 48 GB).
# Env: DORY_MIX (v4), DORY_DROP, DORY_DISTILL=1, HOURS (20), ACCUM (1), BATCH (2 rows per data rank),
#      NOPAD (1: patched tokamax; NOPAD_K / NOPAD_V / NOPAD_NATIVE default 0 0 1), DORY_GDN_CHUNK
#      (128), DORY_GDP_KERNEL (dory; tokamax for the old kernel), DORY_JAX_ATTN, DORY_JAX_REMAT (auto), PRECOMPILE (1: compile every step program first),
#      PRECOMPILE_WORKERS (8), MODEL, OUT, LOG, DORY_JAX_CACHE, DORY_PROFILER_PORT, HF_TOKEN.
set -eu
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
. "$HERE/../scripts/_proc.sh"
[ -n "${HF_TOKEN:-}" ] || [ -s "$HOME/.cache/huggingface/token" ] || \
  echo "warning: no Hugging Face token: Hub streaming may be rate-limited and gated sources won't open"
trainer_running && { echo "a trainer is already running"; exit 1; }
V=${VTORCH:-$HOME/venv312/bin}
export MODEL=${MODEL:-/workspace/base} OUT=${OUT:-/workspace/out} LOG=${LOG:-/workspace/torch_train.log}
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
if [ "${NOPAD:-1}" = 1 ]; then
  [ -d /workspace/code/tokamax_dory/tokamax ] || bash "$HERE/../scripts/install_tokamax_patch.sh"
  export PYTHONPATH=/workspace/code/tokamax_dory${PYTHONPATH:+:$PYTHONPATH}
  export TOKAMAX_KDA_ALIGN_K=${NOPAD_K:-0} TOKAMAX_KDA_ALIGN_V=${NOPAD_V:-0} TOKAMAX_KDA_NATIVE_OUT=${NOPAD_NATIVE:-1}
  echo "patched tokamax: align K=$TOKAMAX_KDA_ALIGN_K V=$TOKAMAX_KDA_ALIGN_V native_out=$TOKAMAX_KDA_NATIVE_OUT"
fi
export DORY_MIX=${DORY_MIX:-v4} DORY_FRESH_DATA=1 DORY_GDN_CHUNK=${DORY_GDN_CHUNK:-128}
export DORY_GDP_KERNEL=${DORY_GDP_KERNEL:-dory}   # jaxtrain/gdp_kernel.py; "tokamax" for the old kernel
export DORY_JAX_CACHE=${DORY_JAX_CACHE:-/workspace/speed/jax_cache} DORY_PROFILER_PORT=${DORY_PROFILER_PORT:-9012}
mkdir -p "$OUT" "$DORY_JAX_CACHE"
export PRECOMPILE=${PRECOMPILE:-1} PRECOMPILE_WORKERS=${PRECOMPILE_WORKERS:-8}
export ACCUM=${ACCUM:-1} BATCH=${BATCH:-2} HOURS=${HOURS:-20} PY="$V/python" TRAIN="$HERE/train.py"
nohup bash -c '
  set -e
  args=(--model "$MODEL" --out "$OUT" --resume-dir "$OUT" --seq 1024 --accum "$ACCUM" --batch "$BATCH"
        --ranks 4 --lr 2e-5 --group-params 170e6 --rotate-steps 40 --log-every 25)
  if [ "$PRECOMPILE" = 1 ]; then
    "$PY" -u "$TRAIN" "${args[@]}" "$@" --precompile --precompile-workers "$PRECOMPILE_WORKERS"
  fi
  exec "$PY" -u "$TRAIN" "${args[@]}" --hours "$HOURS" --export "$@"
' jaxtrain "$@" > "$LOG" 2>&1 < /dev/null &
echo "jax training started pid $! (log $LOG)"
