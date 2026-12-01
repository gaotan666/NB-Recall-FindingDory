#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
run="${1:-输出/全量视频记录}"
python=../envs/model/bin/python
model="${2:-$run/expanded_reader_training/adapter}"
memory=../data/stage_c_video_memory/validation
output="${3:-$run/expanded_reader_evaluation}"
mode="${4:-merged}"
if [[ "$mode" != merged && "$mode" != direct ]]; then
  printf 'Expected merged or direct, got %s\n' "$mode" >&2
  exit 2
fi
requested=()
subset_args=()
contact_args=()
if [[ -n "${FINDINGDORY_CONTACT_LOCATOR:-}" ]]; then
  contact_args=(--contact-locator "$FINDINGDORY_CONTACT_LOCATOR")
fi
if [[ -n "${FINDINGDORY_READER_BASE:-}" ]]; then
  contact_args+=(--reader-base-model "$FINDINGDORY_READER_BASE")
fi
if [[ "${FINDINGDORY_READER_QUANTIZED:-0}" == 1 ]]; then
  contact_args+=(--reader-quantized)
fi
if (( $# > 4 )); then
  shift 4
  requested=("$@")
  subset_args=(--episodes "${requested[@]}")
else
  mapfile -t requested < <(seq 1 100)
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
test -s "$model/adapter_model.safetensors"
mkdir -p "$output/logs"

pids=()
for gpu in {0..2}; do
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    episodes=()
    for episode in "${requested[@]}"; do
      if (( (episode - 1) % 3 == gpu )); then episodes+=("$episode"); fi
    done
    if (( ${#episodes[@]} == 0 )); then exit 0; fi
    "$python" -u read_with_trained_model.py --records "$run/calibrated" --out "$output/transfer_reader" \
      --strategy reader --restore-actions --action-data "$run/manipulation.json" \
      --memory "$memory" --batch-size 4 --reader-adapter "$model" "${contact_args[@]}" \
      --episodes "${episodes[@]}"
  ) > "$output/logs/gpu$gpu.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if (( failed )); then exit 1; fi

if [[ "$mode" == direct ]]; then
  "$python" - "$output" "${requested[@]}" <<'PY'
import sys
from pathlib import Path

from bundle_records import load
from submission3_video_metadata import atomic_json

output = Path(sys.argv[1])
episodes = load(output / "transfer_reader")
requested = {int(number) for number in sys.argv[2:]}
if episodes.keys() != requested:
    raise ValueError("Generated records do not cover the requested videos")
atomic_json(output / "raw_episodes.json",
            {"format": "video_episode_record_v1", "episodes": [episodes[i] for i in sorted(episodes)]})
PY
  "$python" enrich_submission3_metadata.py apply --records "$output/raw_episodes.json" \
    --rgb "$run/rgb" --model "$run/metadata_enrichment.joblib" --out "$output/episodes.json"
else
  "$python" merge_video_record_evidence.py --records "$run/held_object_audit/raw_episodes.json" \
    --specialists "$output/transfer_reader" --out "$output/raw_episodes.json"
  "$python" enrich_submission3_metadata.py apply --records "$output/raw_episodes.json" \
    --rgb "$run/rgb" --model "$run/metadata_enrichment.joblib" --out "$output/attribute_episodes.json"
  if [[ -s "$run/surface_links.joblib" ]]; then
    "$python" link_surface_appearances.py apply --model "$run/surface_links.joblib" \
      --records "$output/attribute_episodes.json" --out "$output/episodes.json"
  else
    cp "$output/attribute_episodes.json" "$output/episodes.json"
  fi
fi
"$python" submission3_video_metadata.py --records "$output/episodes.json" \
  --align-video-evidence --use-generated-candidates --out "$output/predictions.json" "${subset_args[@]}"
"$python" score_offline.py --prediction "$output/predictions.json" --out "$output/score.json"
sha256sum -c "$run/original.sha256"
