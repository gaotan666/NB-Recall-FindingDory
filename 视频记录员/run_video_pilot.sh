#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
python=../envs/model/bin/python
phases="${1:-输出/RGB识别/action_phases.json}"
out="${2:-输出/视频替换_复跑}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
mkdir -p "$out/logs"

pids=()
for gpu in {0..2}; do
  case "$gpu" in
    0) episodes=(4 40 76) ;;
    1) episodes=(16 52 88) ;;
    2) episodes=(28 64) ;;
  esac
  (
    export CUDA_VISIBLE_DEVICES="$gpu"
    "$python" -u phase_decode.py --phases "$phases" --seed 输出/训练后记录_reader \
      --out "$out/transfers" --episodes "${episodes[@]}"
    "$python" -u phase_decode.py --phases "$phases" --seed 输出/最终自建记录 \
      --out "$out/scene_context" --episodes "${episodes[@]}"
  ) > "$out/logs/gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done
for pid in "${pids[@]}"; do wait "$pid"; done
"$python" bundle_records.py --transfers "$out/transfers" --scene-context "$out/scene_context" \
  --out "$out/episodes.json"
"$python" predict_replacement.py --records "$out/episodes.json" --binding-evidence \
  --out "$out/predictions.json"
"$python" score_offline.py --prediction "$out/predictions.json" --replacement-only \
  --out "$out/score.json"
