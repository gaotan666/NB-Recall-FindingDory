"""Build a question-text + visible-clock Time-Based hybrid prediction manifest."""
import collections
import hashlib
import json
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CLOCKS = ROOT / 'data/clock_index_validation.jsonl'
QUESTIONS = ROOT / 'data/answer_segment16_evalset/train.jsonl'
OLD = ROOT / 'reports/stage_c_validation_3100_framepack/hlsr_sim_replay_predictions.json'
OUT_DIR = ROOT / 'reports/event_entity_location_pilot/clock_rule_hybrid'
OUT = OUT_DIR / 'hlsr_clock_rule_predictions.json'

clock_by_episode = collections.defaultdict(dict)
for row in map(json.loads, CLOCKS.open()):
    if row.get('visible_time'):
        clock_by_episode[row['episode']][int(row['clip_index'])] = row['visible_time']


def minutes(value):
    hour, minute = map(int, value.split(':'))
    return 60 * hour + minute


predictions = {}
offline_hits = 0
for row in map(json.loads, QUESTIONS.open()):
    if row['low_level_category'] != 'Time-Based':
        continue
    match = re.search(r'\bat (\d{1,2}:\d{2}) yesterday\b', row['question'].lower())
    if not match:
        raise RuntimeError(f"Cannot parse query clock: {row['question_id']}")
    target = minutes(match.group(1))
    episode = row['memory_key'].split('/')[-1]
    candidates = [(frame, abs(minutes(clock) - target))
                  for frame, clock in clock_by_episode[episode].items()]
    if not candidates:
        raise RuntimeError(f'No accepted visible clocks: {episode}')
    best_delta = min(delta for _, delta in candidates)
    # Fixed rule chosen without per-question labels: earliest sampled frame among
    # all frames tied for the nearest independently read visible clock.
    frame = min(frame for frame, delta in candidates if delta == best_delta)
    hit = frame in row['official_answer'][0]
    offline_hits += int(hit)
    predictions[row['question_id']] = {
        'question_id': row['question_id'], 'query_clock': match.group(1),
        'frame_indices': [frame], 'nearest_clock_delta_minutes': best_delta,
        'offline_hit_audit_only': hit,
    }
assert len(predictions) == 200

payload = json.loads(OLD.read_text())
replaced = []
for episode, tasks in payload['episodes'].items():
    for task_id, item in tasks.items():
        replacement = predictions.get(item['question_id'])
        if replacement is None:
            continue
        item['frame_indices'] = replacement['frame_indices']
        item['model_decision'] = 'ANSWER'
        item['prediction_source'] = 'visible_clock_nearest_earliest'
        item['query_clock'] = replacement['query_clock']
        item['nearest_clock_delta_minutes'] = replacement['nearest_clock_delta_minutes']
        replaced.append(item['question_id'])
assert len(replaced) == 200
payload.update({
    'scope': 'Submission3 base predictions with Time-Based retrieval from visible-clock OCR',
    'base_prediction_manifest': str(OLD.relative_to(ROOT)),
    'clock_index': str(CLOCKS.relative_to(ROOT)),
    'time_predictions_replaced': len(replaced),
    'offline_time_hits_audit_only': offline_hits,
    'offline_time_percent_audit_only': 100 * offline_hits / len(predictions),
    'adapter_sha256': 'clock-rule-' + hashlib.sha256(CLOCKS.read_bytes()).hexdigest(),
})
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
(OUT_DIR / 'time_predictions.jsonl').write_text(''.join(
    json.dumps(row, ensure_ascii=False) + '\n' for row in predictions.values()))
print(json.dumps({'output': str(OUT), 'replaced': len(replaced),
                  'offline_hits': offline_hits, 'offline_percent': 100 * offline_hits / 200},
                 ensure_ascii=False))
