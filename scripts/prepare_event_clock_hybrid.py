"""Add high-confidence event-timeline rules to the visible-clock hybrid manifest."""
import collections
import json
from pathlib import Path

from nb_recall.stage_c import all_destination_groups_hit


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'reports/event_entity_location_pilot/clock_rule_hybrid/hlsr_clock_rule_predictions.json'
RULES = ROOT / 'reports/event_rule_testset_predictions.json'
QUESTIONS = ROOT / 'data/answer_segment16_evalset/train.jsonl'
OUT_DIR = ROOT / 'reports/event_clock_hybrid'
OUT = OUT_DIR / 'hlsr_event_clock_predictions.json'

questions = {row['question_id']: row for row in map(json.loads, QUESTIONS.open())}
rules = json.loads(RULES.read_text())['predictions']
payload = json.loads(BASE.read_text())


def hit(item):
    row = questions[item['question_id']]
    indices = item.get('frame_indices') or []
    if item.get('model_decision') != 'ANSWER' or indices == [-1]:
        return False
    return all_destination_groups_hit(
        [[index] for index in indices], row['official_answer'],
        unordered='unordered' in row['low_level_category'].lower())


before = collections.Counter()
after = collections.Counter()
replaced = 0
for tasks in payload['episodes'].values():
    for item in tasks.values():
        category = item['low_level_category']
        before[(category, 'tasks')] += 1
        before[(category, 'hits')] += hit(item)
        replacement = rules.get(item['question_id'])
        if replacement is not None:
            item['frame_indices'] = replacement['frame_indices']
            item['model_decision'] = 'ANSWER'
            item['prediction_source'] = 'question_blind_event_timeline_rule'
            item['event_rule_subtype'] = replacement['subtype']
            replaced += 1
        after[(category, 'tasks')] += 1
        after[(category, 'hits')] += hit(item)

assert replaced == len(rules)
summary = {}
for category in sorted({key[0] for key in after}):
    summary[category] = {
        'tasks': after[(category, 'tasks')],
        'before_hits': before[(category, 'hits')],
        'after_hits': after[(category, 'hits')],
        'delta': after[(category, 'hits')] - before[(category, 'hits')],
    }
payload.update({
    'scope': 'Submission3 base plus visible-clock and interaction-event timeline retrieval',
    'base_prediction_manifest': str(BASE.relative_to(ROOT)),
    'event_predictions_replaced': replaced,
    'event_rule_offline_audit': summary,
})
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
(OUT_DIR / 'offline_audit.json').write_text(json.dumps({
    'replaced': replaced,
    'base_hits': sum(value for (category, kind), value in before.items() if kind == 'hits'),
    'hybrid_hits': sum(value for (category, kind), value in after.items() if kind == 'hits'),
    'category_results': summary,
}, ensure_ascii=False, indent=2))
print((OUT_DIR / 'offline_audit.json').read_text())
