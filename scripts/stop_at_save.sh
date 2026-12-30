#!/bin/bash
# Wait for the next 30-min save, then stop training cleanly (no work is lost).
# Then relaunch with scripts/launch.sh, or export and delete the VM.
set -u
ST=/workspace/out/trainer_state.pt
before=$(stat -c %Y $ST)
echo "[$(date -u +%T)] waiting for a save newer than $(date -u -d @$before +%T)"
until [ "$(stat -c %Y $ST)" -gt "$before" ]; do sleep 10; done
sleep 20
echo "[$(date -u +%T)] saved: $(grep "{'step'" /workspace/torch_train.log | tail -1 | cut -c1-110)"
TR=$(pgrep -f "bin/torchrun --standalone" | head -1)
[ -n "$TR" ] && kill -TERM "$TR"
for i in $(seq 1 30); do pgrep -f train_torchtpu.py > /dev/null || break; sleep 2; done
pgrep -f train_torchtpu.py > /dev/null && pkill -KILL -f train_torchtpu.py
echo "[$(date -u +%T)] training stopped"
