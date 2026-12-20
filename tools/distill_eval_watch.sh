#!/bin/bash
# Streaming evaluation of a training run while it trains:
#   bash tools/distill_eval_watch.sh RUN_NAME [HOURS]
# Right away, then every HOURS (default 4) while the run's PID is alive: mocap.distill.stream_eval on its last.pt
# (checkpoints are replaced atomically, so reading one mid-run is safe). When the run ends: once
# more on best.pt. Results append to out/distill/stream_eval.jsonl; log in the run folder.
set -u
cd "$(dirname "$0")/.."
RUN=out/distill/runs/$1
HOURS=${2:-4}
OUT=out/distill/stream_eval.jsonl
PID=$(cat "$RUN/pid")
LOG="$RUN/stream_eval_watch.log"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
evaluate() {
  echo "$(date '+%F %T') evaluating $1" >> "$LOG"
  .venv-trt/bin/python -m mocap.distill.stream_eval "$RUN/$1" --tag "$2" --out "$OUT" >> "$LOG" 2>&1
  echo "$(date '+%F %T') done $1 (exit $?)" >> "$LOG"
}
[ -f "$RUN/last.pt" ] && evaluate last.pt "$1@last"        # once now, then every HOURS
while kill -0 "$PID" 2>/dev/null; do
  waited=0
  while [ $waited -lt $((HOURS * 3600)) ] && kill -0 "$PID" 2>/dev/null; do sleep 60; waited=$((waited + 60)); done
  kill -0 "$PID" 2>/dev/null && [ -f "$RUN/last.pt" ] && evaluate last.pt "$1@last"
done
[ -f "$RUN/best.pt" ] && evaluate best.pt "$1@best"
echo "$(date '+%F %T') watcher finished" >> "$LOG"
