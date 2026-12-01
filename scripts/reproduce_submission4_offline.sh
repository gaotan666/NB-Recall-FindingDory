#!/usr/bin/env bash
set -euo pipefail

archive="$(cd -- "$(dirname -- "$0")/.." && pwd)"
out="${1:?Provide a new directory for replay outputs}"
out="$(realpath -m -- "$out")"
if [[ -e "$out" ]]; then
  printf 'Replay directory already exists: %s\n' "$out" >&2
  exit 1
fi
mkdir -p "$out"
cd "$archive/视频记录员"
export PYTHONDONTWRITEBYTECODE=1
python=../envs/model/bin/python
run='输出/全量视频记录/扩大记录器答题范围'
input="$run/房间和时间复核/predictions.json"
for name in 题型证据路由-净增优先-补回看 多组视觉记录-net-gain 位置与顺序复验-net-gain; do
  "$python" select_video_routes_by_family.py --baseline "$input" \
    --apply-policy "$run/$name/routing-policy.json" --out "$out/$name.json"
  input="$out/$name.json"
  cmp "$input" "$run/$name/predictions.json"
done
cmp "$input" "$archive/reports/submission4/predictions.json"
cp -- "$input" "$out/predictions.json"
"$python" score_offline.py --replacement-only --prediction "$out/predictions.json" \
  --out "$out/score.json" > "$out/scoring.log"
cmp "$out/score.json" "$archive/reports/submission4/offline_score.json"
printf 'Replay matches the frozen predictions and offline score.\n'
