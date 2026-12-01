#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
run="${1:-输出/全量视频记录}"
python=../envs/model/bin/python
memory=../data/stage_c_video_memory/validation
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$run/logs"

for ((episode=1; episode<=100; episode++)); do
  test -s "$run/views_with_tags/ep_$episode.json"
  test -s "$run/views_rgb_only/ep_$episode.json"
  test -s "$run/rgb/ep_$episode.joblib"
done
test -s "$run/action_phases.json"
test -s "$run/manipulation.json"

"$python" -u calibrate_visual_metadata.py apply --memory "$memory" \
  --output "$run/calibrated" --second-view "$run/views_rgb_only" --rgb-dir "$run/rgb" \
  "$run"/views_with_tags/ep_*.json > "$run/logs/calibrate.log" 2>&1

pids=()
for gpu in {0..2}; do
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    mapfile -t episodes < <(seq "$((gpu+1))" 3 100)
    "$python" -u read_with_trained_model.py --records "$run/calibrated" --out "$run/transfer_reader" \
      --strategy reader --restore-actions --action-data "$run/manipulation.json" \
      --memory "$memory" --batch-size 4 --episodes "${episodes[@]}"
    "$python" -u phase_decode.py --phases "$run/action_phases.json" --motion "$run/manipulation.json" \
      --memory "$memory" --seed "$run/transfer_reader" --out "$run/generated_episodes" \
      --episodes "${episodes[@]}"
  ) > "$run/logs/records_gpu$gpu.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit 1; fi

"$python" - "$run" <<'PY'
import sys
from pathlib import Path
from bundle_records import load
from submission3_video_metadata import atomic_json

directory = Path(sys.argv[1])
episodes = load(directory / "generated_episodes")
if episodes.keys() != set(range(1, 101)):
    raise ValueError("Expected records for all 100 videos")
atomic_json(directory / "episodes.json", {"format": "video_episode_record_v1",
                                          "episodes": [episodes[i] for i in sorted(episodes)]})
PY

"$python" submission3_video_metadata.py --records "$run/episodes.json" --out "$run/predictions.json"
"$python" score_offline.py --prediction "$run/predictions.json" --out "$run/score.json"
