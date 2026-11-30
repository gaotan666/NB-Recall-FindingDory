#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "$0")/.." && pwd)"
cd "$ROOT"
stage="${1:-help}"

if [[ "$stage" == "verify" ]]; then
  envs/model/bin/python 校验归档.py
  exit 0
fi

if [[ ! -f REPRODUCTION_WORKSPACE.json ]]; then
  echo '请先用 创建复现目录.py 创建独立工作副本，不在冻结归档内运行实验。' >&2
  exit 1
fi

export PYTHONPATH="$ROOT/vendor/findingdory-habitat:$ROOT"
export OMP_NUM_THREADS=4
export TOKENIZERS_PARALLELISM=false
export NCCL_P2P_DISABLE=1
export NCCL_IB_DISABLE=1

case "$stage" in
  stage-a|stage-b|train-data|stage-c|eval-data|answer)
    bash scripts/base_training_pipeline.sh "$stage"
    ;;
  memory)
    bash scripts/base_training_pipeline.sh memory "${2:-train}"
    ;;
  enhance)
    test -s reports/stage_c_validation_3100_framepack/hlsr_sim_replay_predictions.json
    envs/model/bin/python scripts/prepare_clock_rule_hlsr.py
    envs/model/bin/python scripts/audit_event_rule_testset.py
    envs/model/bin/python scripts/prepare_event_clock_hybrid.py
    envs/model/bin/python scripts/build_event_graph_decoder.py
    ;;
  hl)
    test -s reports/event_graph_decoder/hlsr_predictions.json
    pids=()
    for gpu in 0 1 2 3; do
      bash scripts/run_event_graph_hlsr_worker.sh "$gpu" &
      pids+=("$!")
    done
    failed=0
    for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
    [[ "$failed" == 0 ]]
    envs/model/bin/python scripts/aggregate_event_graph_hlsr.py
    ;;
  *)
    echo '阶段：stage-a / stage-b / memory train / train-data / stage-c / memory validation / eval-data / answer / enhance / hl / verify'
    ;;
esac
