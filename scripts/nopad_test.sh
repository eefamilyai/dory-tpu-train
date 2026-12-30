#!/bin/bash
# The whole TPU test of the unpadded GDN kernels. Training must be stopped. Nothing is saved over:
# the benchmark runs only read /workspace/out (see bench_run.sh).
#   bash scripts/nopad_test.sh
# Budget (estimates, not measured): install 1 min; one-chip check about 5 min; then, only if a
# passing config is >= 3% faster on fwd+bwd, two 4-chip runs of 300 steps, about 10-20 min each
# including compile (bench_run.sh cuts each off at 40 min).
set -euo pipefail
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_proc.sh"
REPO=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$HOME/venv312/bin/python}
W=${WORKSPACE:-/workspace}
OVERLAY=$W/code/tokamax_dory
B=${BENCH_DIR:-/tmp/dory/bench}
MIN_GAIN=${MIN_GAIN:-0.03}

if trainer_running; then echo "training is running; not testing"; exit 1; fi
mkdir -p /tmp/dory "$B"

echo "== 1/3 install the patched tokamax (~1 min)"
bash "$REPO/scripts/install_tokamax_patch.sh"

echo "== 2/3 one-chip check: compile, exactness, timing (~5 min)"
rm -f /tmp/dory/nopad_check.json
TPU_VISIBLE_DEVICES=0 PYTHONPATH=$OVERLAY "$PY" "$REPO/tools/nopad_check.py" 2>&1 | tee /tmp/dory/nopad_check.log

BEST=$("$PY" -c '
import json, sys
b = json.load(open("/tmp/dory/nopad_check.json"))["best"]
if b and b["speedup_b2"] >= float(sys.argv[1]):
    print(b["align_k"], b["align_v"], b["native"])
' "$MIN_GAIN")
if [ -z "$BEST" ]; then
  echo "no passing config is >= $MIN_GAIN faster on fwd+bwd at batch 2: skipping the 4-chip A/B"
  exit 0
fi
read -r BK BV BN <<< "$BEST"

echo "== 3/3 4-chip A/B: A = 128/128, NP = K=$BK V=$BV native=$BN (~10-20 min each)"
# Old records would be appended to, so move them aside.
for n in A NP; do
  if [ -e "$B/out_$n" ]; then mv "$B/out_$n" "$B/out_$n.old.$(date +%s)"; fi
done
bash "$REPO/scripts/bench_run.sh" A 300 2 rot 2 1 PYTHONPATH=$OVERLAY \
  TOKAMAX_KDA_ALIGN_K=128 TOKAMAX_KDA_ALIGN_V=128 TOKAMAX_KDA_NATIVE_OUT=0
bash "$REPO/scripts/bench_run.sh" NP 300 2 rot 2 1 PYTHONPATH=$OVERLAY \
  TOKAMAX_KDA_ALIGN_K=$BK TOKAMAX_KDA_ALIGN_V=$BV TOKAMAX_KDA_NATIVE_OUT=$BN
"$PY" "$REPO/tools/bench_cmp.py" A NP
echo "To train with it: NOPAD=1 NOPAD_K=$BK NOPAD_V=$BV NOPAD_NATIVE=$BN bash scripts/launch.sh"
echo "Check the NP loss against A first: $B/out_A/train_log.jsonl and $B/out_NP/train_log.jsonl"
echo NOPAD_TEST_DONE
