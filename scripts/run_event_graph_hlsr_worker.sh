#!/usr/bin/env bash
set -euo pipefail

worker="${1:?worker id 0..3 required}"
ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
STEP=689
MANIFEST='reports/event_graph_decoder/hlsr_predictions.json'
OUT="$ROOT/reports/stage_c_validation_${STEP}_framepack/hlsr_official"
LOG="$ROOT/reports/event_graph_decoder/hlsr_logs"
cd "$ROOT"
mkdir -p "$OUT" "$LOG"
export PYTHONPATH="$ROOT/vendor/findingdory-habitat:$ROOT"
export CUDA_VISIBLE_DEVICES="$worker"
export OMP_NUM_THREADS=2

for episode in $(seq 1 100); do
  (( (episode - 1) % 4 == worker )) || continue
  result="$OUT/ep_${episode}.json"
  [[ -s "$result" ]] && continue
  extra=()
  if [[ "$episode" == 38 ]]; then
    extra=(--alignment-video data/sim_replay/validation/ep_38.mp4)
  fi
  success=0
  for attempt in 1 2; do
    if "$ROOT/envs/habitat/bin/python" -u \
      "$ROOT/scripts/eval_findingdory_hlsr_cached_framepack.py" \
      --step "$STEP" --episode "$episode" --seed 100 \
      --prediction-manifest "$MANIFEST" "${extra[@]}" \
      > "$LOG/ep_${episode}.log" 2>&1; then
      success=1
      break
    fi
  done
  if [[ "$success" != 1 ]]; then
    echo "episode $episode failed twice" >&2
  fi
done
