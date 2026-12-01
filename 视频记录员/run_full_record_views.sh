#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
run_dir="${1:-输出/全量视频记录}"
python=../envs/model/bin/python
videos=../data/findingdory-subsampled-96/videos/val
memory=../data/stage_c_video_memory/validation
batch_size="${FINDINGDORY_VIDEO_BATCH:-1}"
mkdir -p "$run_dir"/{logs,views_with_tags,views_rgb_only}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

worker() {
  local view="$1" gpu="$2" tag_option=() required=() ep
  if [[ "$view" == views_rgb_only ]]; then tag_option=(--without-tags); fi
  for ((ep=gpu+1; ep<=100; ep+=3)); do
    if [[ -s "$run_dir/$view/ep_$ep.json" ]]; then continue; fi
    required+=("$videos/ep_$ep.mp4")
  done
  if (( ${#required[@]} )); then
    "$python" -u generate.py --stage-a-cache "$memory" --out-dir "$run_dir/$view" --batch-size "$batch_size" \
      "${tag_option[@]}" "${required[@]}"
  fi
}

pids=()
for gpu in {0..2}; do
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    worker views_with_tags "$gpu"
    worker views_rgb_only "$gpu"
  ) > "$run_dir/logs/video_gpu$gpu.log" 2>&1 &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
exit "$failed"
