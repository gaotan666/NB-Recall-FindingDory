#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "$0")"
run="${1:?Run directory required}"
training="${2:?Training directory required}"
trainer="${3:?Trainer PID required}"
python=../envs/model/bin/python
baseline="$run/最佳实测/predictions.json"

await_checkpoint() {
  local marker="$1"
  while ! rg -Fqx "$marker" "$training/train.log"; do
    if ! kill -0 "$trainer" 2>/dev/null; then
      tail -35 "$training/train.log" >&2
      exit 1
    fi
    sleep 5
  done
}

for update in 330 390; do
  model="$training/checkpoint-$update"
  probe="$training/回归抽查_$update"
  await_checkpoint "Saved checkpoint $model"
  mkdir -p "$probe"
  bash evaluate_expanded_video_reader.sh "$run" "$model" "$probe" direct \
    4 17 30 40 53 66 76 89 99 > "$probe/run.log" 2>&1
  "$python" check_reader_regressions.py --baseline "$baseline" --candidate "$probe/predictions.json" \
    --allow-subset --out "$probe/regressions.json"
done

await_checkpoint "Saved $training/adapter"
full="$training/全量复测"
mkdir -p "$full"
bash evaluate_expanded_video_reader.sh "$run" "$training/adapter" "$full" direct > "$full/run.log" 2>&1
"$python" check_reader_regressions.py --baseline "$baseline" --candidate "$full/predictions.json" \
  --out "$full/regressions.json" --fill-abstentions "$full/只补原弃答_predictions.json"
"$python" score_offline.py --prediction "$full/只补原弃答_predictions.json" \
  --out "$full/只补原弃答_score.json" > "$full/只补原弃答_score.log"
