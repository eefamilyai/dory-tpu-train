#!/bin/bash
# Start (or resume) training with the settings that worked best on the 2026-12-30 run.
# Resumes from /workspace/out/trainer_state.pt when it exists. Log: /workspace/torch_train.log
#   DORY_MIX=v2           17-source data mix (English, Chinese, code, math, books, empathy, teaching)
#   DORY_FRESH_DATA=1     new rows on every relaunch (no replay of each dataset's head)
#   DORY_GDN_GROUPED=1    exact grouped delta-rule kernel (tokamax gated_delta_net)
#   DORY_GDN_CHUNK=128, DORY_GDN_CFG=two_pass_bf16=1, DORY_GDN_DTYPE=bf16   1.7x faster kernel
#   ACCUM=1 BATCH=2       same 8192 tokens per step as ACCUM=2 BATCH=1, 1.15x faster (half the host
#                         dispatches per token; measured live 2026-12-30)
# Fallback if the bf16 setting misbehaves: replace the last three with DORY_GDN_CHUNK=64 (fp32).
set -eu
cd /workspace/code
env DORY_MIX=v2 DORY_FRESH_DATA=1 DORY_GDN_GROUPED=1 \
    DORY_GDN_CHUNK=${DORY_GDN_CHUNK:-128} DORY_GDN_CFG=${DORY_GDN_CFG-two_pass_bf16=1} DORY_GDN_DTYPE=${DORY_GDN_DTYPE-bf16} \
    DEFER_AND_FUSE=1 SEQ=1024 SEQ_MAX=1024 ACCUM=${ACCUM:-1} BATCH=${BATCH:-2} \
    bash torchtpu_run.sh --log-every 25 "$@"
