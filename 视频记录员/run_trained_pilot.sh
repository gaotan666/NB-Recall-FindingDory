#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
strategy="${1:-reader}"
case "$strategy" in
  reader|agreement) ;;
  *) printf '%s\n' 'Expected reader or agreement' >&2; exit 2 ;;
esac
python=../envs/model/bin/python
outputs="输出/训练后记录_${strategy}"
prefix="输出/离线小测/after_training_${strategy}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
test -s 输出/动作阅读训练/adapter/adapter_model.safetensors

pids=()
CUDA_VISIBLE_DEVICES=0 "$python" -u read_with_trained_model.py --records 输出/最终自建记录 \
  --out "$outputs" --strategy "$strategy" --restore-actions --episodes 4 40 76 \
  > "日志/训练后记录_${strategy}_gpu0.log" 2>&1 &
pids+=("$!")
CUDA_VISIBLE_DEVICES=1 "$python" -u read_with_trained_model.py --records 输出/最终自建记录 \
  --out "$outputs" --strategy "$strategy" --restore-actions --episodes 16 52 88 \
  > "日志/训练后记录_${strategy}_gpu1.log" 2>&1 &
pids+=("$!")
CUDA_VISIBLE_DEVICES=2 "$python" -u read_with_trained_model.py --records 输出/最终自建记录 \
  --out "$outputs" --strategy "$strategy" --restore-actions --episodes 28 64 \
  > "日志/训练后记录_${strategy}_gpu2.log" 2>&1 &
pids+=("$!")
for pid in "${pids[@]}"; do wait "$pid"; done
"$python" audit.py "$outputs"/ep_*.json > "${prefix}_record_check.json"
"$python" predict_replacement.py --records "$outputs" --out "${prefix}_predictions.json"
"$python" score_offline.py --prediction "${prefix}_predictions.json" --out "${prefix}_score.json"
