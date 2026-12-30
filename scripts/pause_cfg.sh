#!/bin/bash
# Tune the grouped GDN kernel (Claude, 2026-12-30). Run only with the run owner's approval.
# At the next 30-min save: stop training, benchmark the kernel's config options on chip 0 against
# float64 references from 6 real layers (gdn_cfg_bench.py), and relaunch with the fastest option
# that passes the limits in choose_cfg.py (or unchanged if none is >= 8% faster).
# Fallbacks: if the new run dies or logs a NaN in its first steps -> same without batch 2 -> the
# current settings. Watchdog for 90 min: if the new run dies, relaunch the current settings; if it
# is >= 3% slower per layer pass after 25 min, go back to the current settings at the next save.
# Log: /tmp/dory/pause_cfg.log, ends with PAUSE_CFG_DONE. Needs /tmp/dory/layer_act/*.npz + *_ref.npy
# (tools/layer_scan.py phase 1, then tools/grouped_check.py cpu). This is the script that found the
# bf16 setting scripts/launch.sh now uses; SAFE below is the fp32 setting it started from.
set -u
REPO=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p /tmp/dory
LOG=/tmp/dory/pause_cfg.log
exec >> $LOG 2>&1
BASE_ENV="DORY_MIX=v2 DORY_FRESH_DATA=1 DORY_GDN_GROUPED=1"
SAFE="DORY_GDN_CHUNK=64"
PY=$HOME/venv312/bin/python
ST=/workspace/out/trainer_state.pt
C=/workspace/code
say() { echo "[$(date -u +%T)] $*"; }
launch() {  # $1 = kernel env, $2 = batch (1 or 2)
  local b=${2:-1} a=2
  [ "$b" = 2 ] && a=1
  cd $C
  env $BASE_ENV $1 DEFER_AND_FUSE=1 SEQ=1024 SEQ_MAX=1024 ACCUM=$a BATCH=$b bash torchtpu_run.sh --log-every 25
  say "launched with: $BASE_ENV $1 ACCUM=$a BATCH=$b"
}
stop_training() {
  TR=$(pgrep -f "bin/torchrun --standalone" | head -1)
  say "stopping torchrun pid ${TR:-none}"
  [ -n "$TR" ] && kill -TERM $TR
  for i in $(seq 1 30); do pgrep -f train_torchtpu.py > /dev/null || break; sleep 2; done
  if pgrep -f train_torchtpu.py > /dev/null; then
    say "workers still alive, SIGKILL"; pkill -KILL -f train_torchtpu.py; sleep 5
  fi
  say "training stopped"
}
healthy() {  # 0 once 2 step lines are logged; 1 if it dies, logs NaN, or nothing in 12 min
  for i in $(seq 1 72); do
    sleep 10
    if ! pgrep -f train_torchtpu.py > /dev/null; then say "training died"; return 1; fi
    if grep "{'step'" /workspace/torch_train.log | grep -qi nan; then say "NaN loss"; return 1; fi
    [ "$(grep -c "{'step'" /workspace/torch_train.log)" -ge 2 ] && return 0
  done
  say "no step lines after 12 min"; return 1
}
failed() {  # $1 = tag
  grep -E "Error|Traceback|non-finite" /workspace/torch_train.log | tail -5 | cut -c1-200
  cp /workspace/torch_train.log /tmp/dory/torch_train.cfg_fail_$1.log
  stop_training
}
safe_relaunch() {
  cp $C/gdn_grouped.py.bak-claude-cfg $C/gdn_grouped.py
  launch "$SAFE" 1
  healthy && say "running with the current settings" || say "WARNING: current settings did not come up either"
}
wait_save() {
  local before=$(stat -c %Y $ST)
  say "waiting for a save newer than $(date -u -d @$before +%T)"
  for i in $(seq 1 240); do
    [ "$(stat -c %Y $ST 2>/dev/null || echo 0)" -gt "$before" ] && break
    sleep 10
  done
  sleep 20
  say "save at $(date -u -d @$(stat -c %Y $ST) +%T); last log: $(grep "{'step'" /workspace/torch_train.log | tail -1 | cut -c1-110)"
}

wait_save
REF=$($PY $REPO/tools/speed_norm.py 15 1 | grep -o "median [0-9.]*" | cut -d" " -f2)
say "speed before the pause: ${REF:-?} s per 1000 layer passes"
stop_training

cd /tmp/dory
rm -f gdn_cfg_bench.json
say "kernel config bench on chip 0"
TPU_VISIBLE_DEVICES=0 timeout 900 $PY -u $REPO/tools/gdn_cfg_bench.py 2>&1 | grep -v -E "^I0000|^W0000|^E0000|WARNING: All" \
  | grep -E "ms|FAIL|DONE|Error" | cut -c1-260 | tee /tmp/dory/gdn_cfg_bench_tpu.out
if [ -f gdn_cfg_bench.json ]; then
  CH=$($PY $REPO/tools/choose_cfg.py gdn_cfg_bench.json 2>> $LOG)
else
  CH=$(printf "NONE\nB1")
fi
ENV=$(echo "$CH" | sed -n 1p)
B=$(echo "$CH" | sed -n 2p | tr -d B)
say "choice: kernel env '$ENV', batch $B"

cp -n $C/gdn_grouped.py $C/gdn_grouped.py.bak-claude-cfg
if [ "$ENV" = NONE ] && [ "$B" = 1 ]; then
  say "nothing is enough faster; relaunching unchanged"
  safe_relaunch
  say "PAUSE_CFG_DONE"; exit 0
fi
[ "$ENV" = NONE ] && ENV="$SAFE"
cp $REPO/train/gdn_grouped.py $C/gdn_grouped.py
CUR_ENV="$ENV"; CUR_B=$B
launch "$ENV" $B
if ! healthy; then
  failed a
  if [ "$B" = 2 ]; then
    CUR_B=1; launch "$ENV" 1
    if ! healthy; then failed b; CUR_ENV=""; fi
  else
    CUR_ENV=""
  fi
  if [ -z "$CUR_ENV" ]; then say "falling back to the current settings"; safe_relaunch; say "PAUSE_CFG_DONE"; exit 0; fi
fi
say "running with: $CUR_ENV batch $CUR_B"
T0=$(date +%s)

# watchdog (90 min) and speed check at 25 min
checked=0
while [ $(( $(date +%s) - T0 )) -lt 5400 ]; do
  sleep 30
  if ! pgrep -f train_torchtpu.py > /dev/null; then
    say "new run died"; failed w; safe_relaunch; say "PAUSE_CFG_DONE"; exit 0
  fi
  if [ $checked = 0 ] && [ $(( $(date +%s) - T0 )) -ge 1500 ]; then
    checked=1
    NEW=$($PY $REPO/tools/speed_norm.py 12 1 | grep -o "median [0-9.]*" | cut -d" " -f2)
    say "speed after the switch: ${NEW:-?} s per 1000 layer passes (before ${REF:-?})"
    if [ -n "$NEW" ] && [ -n "$REF" ] && $PY -c "import sys; sys.exit(0 if $NEW > 1.03 * $REF else 1)"; then
      say "slower than before; going back at the next save"
      wait_save; stop_training; safe_relaunch; say "PAUSE_CFG_DONE"; exit 0
    fi
  fi
done
say "watchdog finished; still running with: $CUR_ENV batch $CUR_B"
say "PAUSE_CFG_DONE"
