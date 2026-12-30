#!/bin/bash
# The 2026-12-30 A/B series: same resume step, loops fixed at 2, groups rotating, 300 steps each.
# A 6 s profile is captured in each run after 200 steps (read it with tools/xp_timeline.py for the
# chips' busy share, tools/xp_gapcause.py for what the host does while they are idle).
# Training must be stopped. Log: $B/series.log
set -u
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_proc.sh"
S=$(dirname $(readlink -f $0))
B=${BENCH_DIR:-/tmp/dory/bench}
V=${VTORCH:-$HOME/venv312/bin}
mkdir -p $B
exec >> $B/series.log 2>&1
say() { echo "[$(date -u +%T)] $*"; }
cap() {
  for i in $(seq 1 150); do
    n=$(grep -c '"wall"' $B/out_$1/train_log.jsonl 2>/dev/null)
    [ "${n:-0}" -ge 20 ] && break
    sleep 10
  done
  trainer_running || return
  timeout 120 $V/python -m jax.collect_profile ${DORY_PROFILER_PORT:-9012} 6000 --log_dir $B/prof_$1 --no_perfetto_link > /dev/null 2>&1
  say "$1 profile: $(ls -t $B/prof_$1/plugins/profile/*/*.xplane.pb 2>/dev/null | head -1)"
}
run() {  # name batch accum [VAR=value ...]
  local n=$1 b=$2 a=$3
  shift 3
  rm -rf $B/out_$n $B/prof_$n
  cap $n &
  say "run $n: batch $b accum $a $*"
  bash $S/bench_run.sh $n 300 2 rot $b $a "$@" | tail -n 2
  wait
}
run A 2 1
run GF 2 1 DORY_GC=50 DORY_FROZEN_CACHE=1
run B4 4 1
say "SERIES_DONE"
