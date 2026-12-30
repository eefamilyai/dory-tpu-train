# Process matching for the trainer; sourced by the other scripts.
# Matches the torchrun launcher and its python workers by how their command lines start, so a
# shell or ssh command that only mentions train_torchtpu.py or torchrun never counts as training
# (a plain `pgrep -f train_torchtpu.py` matched the caller's own ssh command and refused to run).
TRAINER_RE='^[^ ]*python[0-9.]* (-u )?train_torchtpu\.py'
TORCHRUN_RE='^[^ ]*python[0-9.]* [^ ]*bin/torchrun --standalone'
trainer_running() { pgrep -f "$TRAINER_RE" > /dev/null || pgrep -f "$TORCHRUN_RE" > /dev/null; }
torchrun_pid() { pgrep -f "$TORCHRUN_RE" | head -1; }
kill_workers() { pkill -KILL -f "$TRAINER_RE"; pkill -KILL -f "$TORCHRUN_RE"; true; }
