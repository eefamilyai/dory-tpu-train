#!/bin/bash
# Start (or resume) training with the settings that worked best on the 2026-12-30 run.
# Resumes from /workspace/out/trainer_state.pt when it exists. Log: /workspace/torch_train.log
#   DORY_MIX=v3           18 sources; dialogue / question-answer sources in the chat template with
#                         loss on the assistant replies only (v2 = all plain text, which broke the
#                         chat answer format on 2026-12-30). nemo_chat is gated: accept its terms on
#                         Hugging Face and export HF_TOKEN, or add DORY_DROP=nemo_chat
#   Run scripts/quiz_guard.sh next to it (stops training if the quiz scores fall).
#   DORY_FRESH_DATA=1     new rows on every relaunch (no replay of each dataset's head)
#   DORY_GDN_GROUPED=1    exact grouped delta-rule kernel (tokamax gated_delta_net)
#   DORY_GDN_CHUNK=128, DORY_GDN_CFG=two_pass_bf16=1, DORY_GDN_DTYPE=bf16   1.7x faster kernel
#   ACCUM=1 BATCH=2       same 8192 tokens per step as ACCUM=2 BATCH=1, 1.15x faster (half the host
#                         dispatches per token; measured live 2026-12-30)
# Fallback if the bf16 setting misbehaves: replace the last three with DORY_GDN_CHUNK=64 (fp32).
# Unpadded GDN kernels (RUNBOOK "Unpadded GDN kernels"), on by default since the 2026-12-30 TPU
# test: bit-identical loss, median 10.0k -> 12.8k tok/s. The patched tokamax copy is installed on
# the first launch. NOPAD=0 uses the stock tokamax; NOPAD_K / NOPAD_V / NOPAD_NATIVE pick another
# config (defaults 0 0 1 = no K or V padding, output written in its final layout).
set -eu
HERE=$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")
[ -n "${HF_TOKEN:-}" ] || [ -s "$HOME/.cache/huggingface/token" ] || \
  echo "warning: no Hugging Face token: Hub streaming may be rate-limited and gated sources won't open"
cd /workspace/code
if [ "${NOPAD:-1}" = 1 ]; then
  [ -d /workspace/code/tokamax_dory/tokamax ] || bash "$HERE/install_tokamax_patch.sh"
  export PYTHONPATH=/workspace/code/tokamax_dory${PYTHONPATH:+:$PYTHONPATH}
  export TOKAMAX_KDA_ALIGN_K=${NOPAD_K:-0} TOKAMAX_KDA_ALIGN_V=${NOPAD_V:-0} TOKAMAX_KDA_NATIVE_OUT=${NOPAD_NATIVE:-1}
  echo "patched tokamax: align K=$TOKAMAX_KDA_ALIGN_K V=$TOKAMAX_KDA_ALIGN_V native_out=$TOKAMAX_KDA_NATIVE_OUT"
fi
env DORY_MIX=${DORY_MIX:-v3} DORY_FRESH_DATA=1 DORY_GDN_GROUPED=1 \
    DORY_GDN_CHUNK=${DORY_GDN_CHUNK:-128} DORY_GDN_CFG=${DORY_GDN_CFG-two_pass_bf16=1} DORY_GDN_DTYPE=${DORY_GDN_DTYPE-bf16} \
    DEFER_AND_FUSE=1 SEQ=1024 SEQ_MAX=1024 ACCUM=${ACCUM:-1} BATCH=${BATCH:-2} \
    bash torchtpu_run.sh --log-every 25 "$@"
