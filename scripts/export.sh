#!/bin/bash
# Stop training at the next save, build the full model and copy it to the bucket, verified.
#   BUCKET=gs://my-dory-ckpt bash scripts/export.sh        Log: /tmp/dory/export.log
# Checks the bucket FIRST (before stopping anything): the VM's service account must be allowed to
# create objects. On 2026-12-30 it could read the bucket but not write it, and the export only
# failed at the end (see LESSONS.md). Uploads to new names only, never overwrites, and compares
# CRC32C checksums of every large file.
set -u
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_proc.sh"
: "${BUCKET:?set BUCKET=gs://...}"
mkdir -p /tmp/dory
LOG=/tmp/dory/export.log
exec > >(tee -a $LOG) 2>&1
PY=${VTORCH:-$HOME/venv312/bin}/python
ST=/workspace/out/trainer_state.pt
S0=$(dirname $(readlink -f $0))
export CLOUDSDK_CORE_DISABLE_PROMPTS=1 CLOUDSDK_STORAGE_PARALLEL_COMPOSITE_UPLOAD_ENABLED=False
say() { echo "[$(date -u +%T)] $*"; }
echo "write test $(date -u +%s)" > /tmp/dory/write_test.txt
if ! gcloud storage cp /tmp/dory/write_test.txt $BUCKET/write_test/$(hostname)-$(date -u +%s).txt > /tmp/dory/write_test.err 2>&1; then
  say "CANNOT WRITE TO $BUCKET; training left running. Error:"
  grep -i -e error -e denied /tmp/dory/write_test.err | head -n 3
  say "Fix from a machine with owner rights, then rerun:"
  say "  gcloud storage buckets add-iam-policy-binding $BUCKET --member=serviceAccount:<PROJECT_NUMBER>-compute@developer.gserviceaccount.com --role=roles/storage.objectCreator"
  exit 1
fi
say "bucket write test ok"
if trainer_running; then
  bash $S0/stop_at_save.sh
fi
STEP=$($PY -c "import torch; s=torch.load('$ST', map_location='cpu', weights_only=True); print(s['step'], s['tokens'])")
S=$(echo $STEP | cut -d" " -f1)
say "final state: step/tokens $STEP"
rm -rf /workspace/final
$PY $S0/merge_state.py --base /workspace/base --state $ST --out /workspace/final 2>&1 | tail -n 3
DEST=$BUCKET/final-step$S
say "uploading to $DEST"
gcloud storage cp -r /workspace/final/* $DEST/ 2>&1 | tail -n 1
gcloud storage cp $ST $BUCKET/trainer_state_step$S.pt 2>&1 | tail -n 1
gcloud storage cp /workspace/out/train_log.jsonl $BUCKET/logs-step$S/ 2>&1 | tail -n 1
ok=1
for pair in "/workspace/final/model.safetensors|$DEST/model.safetensors" "$ST|$BUCKET/trainer_state_step$S.pt"; do
  L=${pair%%|*}; Rm=${pair#*|}
  a=$(gcloud storage hash "$L" --skip-md5 2>/dev/null | grep crc32c | awk '{print $2}')
  b=$(gcloud storage objects describe "$Rm" 2>/dev/null | grep crc32c | awk '{print $2}')
  if [ -n "$a" ] && [ "$a" = "$b" ]; then say "verified $(basename $L) crc32c $a"; else say "MISMATCH or missing: $Rm (local $a, bucket $b)"; ok=0; fi
done
[ $ok = 1 ] && say "EXPORT_DONE" || say "EXPORT_FAILED: keep the VM, the files are only on its disk"
