#!/bin/bash
# Quiz the model on every save and stop training if its chat answers start to break
# (2026-12-30: plain-text training took ARC letter accuracy from 0.87 to 0.21 unnoticed).
#   BUCKET=gs://my-dory-ckpt nohup bash scripts/quiz_guard.sh > /tmp/dory/quiz_guard.log 2>&1 &
# Start it before or right after launch.sh, while /workspace/out/trainer_state.pt is still the
# start point: that state is quizzed first and is the baseline.
# Each new save is copied and quizzed with tools/mcq_check.py (ARC-Challenge + MMLU, N questions
# each, answer with one letter; CPU, low priority, on cores the trainer does not use, ~10 min).
#   pass: the copy becomes /workspace/out/last_good_state.pt (and $BUCKET/last_good_state.pt)
#         and is also kept as $BUCKET/saves/save_step_<step>.pt
#   fail: ARC or MMLU more than DROP below the baseline. Two fails in a row stop training at once;
#         resume from last_good_state.pt after fixing the data. Results: /tmp/dory/quiz_log.jsonl
set -u
. "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/_proc.sh"
S=$(cd "$(dirname "$0")" && pwd)
R=$S/..
PY=${VTORCH:-$HOME/venv312/bin}/python
ST=/workspace/out/trainer_state.pt
SNAP=/workspace/out/quiz_snapshot.pt
GOOD=/workspace/out/last_good_state.pt
N=${N:-100}
DROP=${DROP:-0.08}
CORES=${CORES:-150-179}
LOG=/tmp/dory/quiz_log.jsonl
mkdir -p /tmp/dory
say() { echo "[$(date -u +%T)] $*"; }

quiz() {  # state file -> json result path
  local out=/tmp/dory/quiz_$(date -u +%s).json
  TPU_VISIBLE_DEVICES= JAX_PLATFORMS=cpu MCQ_OUT=$out taskset -c $CORES nice -n 19 \
    $PY $R/tools/mcq_check.py trained $N "$1" > /tmp/dory/quiz_last.out 2>&1
  [ -s "$out" ] && echo "$out"
}
field() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }

[ -f "$ST" ] || { say "no $ST yet"; exit 1; }
if [ ! -s /tmp/dory/quiz_baseline.json ]; then
  say "quizzing the start point (baseline)"
  cp "$ST" $SNAP
  b=$(quiz $SNAP) || { say "baseline quiz failed:"; tail -n 5 /tmp/dory/quiz_last.out; exit 1; }
  cp "$b" /tmp/dory/quiz_baseline.json
  cp $SNAP $GOOD
fi
BA=$(field /tmp/dory/quiz_baseline.json arc_challenge)
BM=$(field /tmp/dory/quiz_baseline.json mmlu)
say "baseline: ARC $BA, MMLU $BM (step $(field /tmp/dory/quiz_baseline.json step)); stop if either falls more than $DROP below, twice in a row"
last=$(stat -c %Y "$ST")
fails=0
while true; do
  sleep 60
  trainer_running || { say "training is not running; guard exits"; exit 0; }
  now=$(stat -c %Y "$ST" 2>/dev/null || echo "$last")
  [ "$now" -gt "$last" ] || continue
  last=$now
  sleep 20  # let the rename settle
  cp "$ST" $SNAP
  r=$(quiz $SNAP) || { say "quiz failed to run:"; tail -n 5 /tmp/dory/quiz_last.out; continue; }
  A=$(field "$r" arc_challenge); M=$(field "$r" mmlu); STEP=$(field "$r" step)
  ok=$($PY -c "import sys; a,m,ba,bm,d=map(float,sys.argv[1:]); print(int(a >= ba - d and m >= bm - d))" $A $M $BA $BM $DROP)
  echo "{\"step\": $STEP, \"arc\": $A, \"mmlu\": $M, \"pass\": $ok}" >> $LOG
  if [ "$ok" = 1 ]; then
    fails=0
    cp $SNAP $GOOD
    say "step $STEP: ARC $A, MMLU $M: pass, kept as last_good_state.pt"
    [ -n "${BUCKET:-}" ] && gcloud storage cp $GOOD $BUCKET/last_good_state.pt 2>&1 | tail -n 1
    # keep every passing save, so the final pick can compare them (server-side copy, no second upload)
    [ -n "${BUCKET:-}" ] && gcloud storage cp $BUCKET/last_good_state.pt $BUCKET/saves/save_step_$STEP.pt 2>&1 | tail -n 1
  else
    fails=$((fails + 1))
    say "step $STEP: ARC $A, MMLU $M: BELOW baseline ($BA, $BM) - $DROP (fail $fails of 2)"
    if [ $fails -ge 2 ]; then
      say "STOPPING training: two failed quizzes in a row. Last good state: $GOOD"
      TR=$(torchrun_pid)
      [ -n "$TR" ] && kill -TERM "$TR"
      exit 2
    fi
  fi
done
