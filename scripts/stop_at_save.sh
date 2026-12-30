#!/bin/bash
# Wait for the next 30-min save, then stop training cleanly (no work is lost).
# Then relaunch with scripts/launch.sh, or export and delete the VM.
set -u
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_proc.sh"
ST=/workspace/out/trainer_state.pt
before=$(stat -c %Y $ST)
echo "[$(date -u +%T)] waiting for a save newer than $(date -u -d @$before +%T)"
until [ "$(stat -c %Y $ST)" -gt "$before" ]; do sleep 10; done
sleep 20
echo "[$(date -u +%T)] saved: $(grep "{'step'" /workspace/torch_train.log | tail -1 | cut -c1-110)"
TR=$(torchrun_pid)
[ -n "$TR" ] && kill -TERM "$TR"
for i in $(seq 1 30); do trainer_running || break; sleep 2; done
trainer_running && kill_workers
echo "[$(date -u +%T)] training stopped"
