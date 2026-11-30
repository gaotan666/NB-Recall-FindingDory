"""Audit question-blind interaction-event rules on all public validation questions."""
import collections
import json
import re
from pathlib import Path

from nb_recall.stage_c import all_destination_groups_hit


ROOT = Path(__file__).resolve().parents[1]
ROWS = list(map(json.loads, (ROOT / 'data/answer_segment16_evalset/train.jsonl').open()))
OLD = json.loads((ROOT / 'reports/stage_c_validation_3100_framepack/'
                  'hlsr_sim_replay_predictions.json').read_text())
ACTIVE = {'full_body_action', 'snap_object', 'desnap_object',
          'manipulation_mode', 'empty_action'}
ORDINAL = {'first': 0, 'second': 1, 'third': 2, 'fourth': 3, 'fifth': 4,
           'sixth': 5, 'seventh': 6, 'eighth': 7, 'ninth': 8,
           'tenth': 9, '10th': 9}

old_by_question = {}
for tasks in OLD['episodes'].values():
    for item in tasks.values():
        old_by_question[item['question_id']] = item

cache = {}


def interaction_runs(memory_key):
    if memory_key in cache:
        return cache[memory_key]
    path = (ROOT / 'data/answer_evalset_3100_plus1000/original_video_memory' /
            memory_key / 'observations.jsonl')
    frames = []
    for row in map(json.loads, path.open()):
        prediction = row.get('prediction') or {}
        event = next((node for node in prediction.get('nodes', [])
                      if node.get('type') == 'Event'), None)
        content = (event or {}).get('content') or {}
        frames.append((int(row['clip_index']), content.get('action'),
                       set(content.get('visible_categories') or [])))
    groups, current = [], []
    for frame in frames:
        if frame[1] in ACTIVE:
            if current and frame[0] > current[-1][0] + 1:
                groups.append(current)
                current = []
            current.append(frame)
        elif current:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    groups = [group for group in groups if any(
        frame[1] in {'full_body_action', 'snap_object', 'desnap_object',
                     'manipulation_mode'} for frame in group)]
    runs = []
    for index, group in enumerate(groups):
        special = [frame[0] for frame in group
                   if frame[1] in {'snap_object', 'desnap_object'}]
        runs.append({
            'frame': special[0] if special else group[len(group) // 2][0],
            'start': group[0][0], 'end': group[-1][0],
            'actions': {frame[1] for frame in group},
            'categories': set().union(*(frame[2] for frame in group)),
            'kind': 'pick' if index % 2 == 0 else 'place',
        })
    cache[memory_key] = runs
    return runs


def mentioned_noun(question):
    match = re.search(r'all the (.+?) you (?:placed|picked)', question)
    if not match:
        return None
    noun = match.group(1).replace(' ', '_')
    # These are quantifier superclasses, not literal visual categories.  Treating
    # them as names filtered every run and silently disabled tasks 52/53/58/59.
    return None if noun in {'object', 'objects', 'receptacle', 'receptacles'} else noun


def revisitation(row):
    question = row['question'].lower()
    runs = interaction_runs(row['memory_key'])
    if 'receptacles you interacted' in question:
        chosen, subtype = runs, 'all_receptacles'
    elif 'placed objects on' in question:
        chosen, subtype = [run for run in runs if run['kind'] == 'place'], 'placed'
    elif 'objects you interacted' in question:
        chosen, subtype = [run for run in runs if run['kind'] == 'place'], 'objects'
    elif 'picked objects from' in question:
        chosen, subtype = [run for run in runs if run['kind'] == 'pick'], 'picked'
    else:
        return None, 'unsupported'
    noun = mentioned_noun(question)
    if noun:
        chosen = [run for run in chosen if noun in run['categories']]
        subtype += '_specific'
    if not chosen:
        return None, subtype
    if row['low_level_category'] == 'Ordered Revisitation':
        tail = question.split('the order to revisit them is:')[-1]
        order = [ORDINAL[word] for word in re.findall(
            r'first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|10th', tail)]
        if not order or max(order) >= len(chosen):
            return None, subtype
        chosen = [chosen[index] for index in order]
    return [[run['frame']] for run in chosen], subtype


def ordinal(question):
    match = re.search(
        r'\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|10th)\b',
        question)
    return ORDINAL[match.group(1)] if match else None


def simple_interaction_order(row):
    question = row['question'].lower()
    index = ordinal(question)
    if index is None:
        return None, 'relative'
    runs = interaction_runs(row['memory_key'])
    picks = [run for run in runs if run['kind'] == 'pick']
    places = [run for run in runs if run['kind'] == 'place']
    if 'object' in question and ('interacted with yesterday' in question or
                                 'object that you picked from' in question):
        source, subtype = places, 'object'
    elif 'receptacle' in question and 'placed' in question:
        source, subtype = places, 'placed_receptacle'
    elif 'receptacle' in question and 'picked' in question:
        source, subtype = picks, 'picked_receptacle'
    else:
        return None, 'unsupported'
    return ([[source[index]['frame']]] if index < len(source) else None), subtype


def duration(row):
    question = row['question'].lower()
    runs = interaction_runs(row['memory_key'])
    pairs = []
    for index in range(0, len(runs) - 1, 2):
        if runs[index]['kind'] == 'pick' and runs[index + 1]['kind'] == 'place':
            pairs.append((runs[index + 1]['start'] - runs[index]['end'],
                          runs[index + 1]))
    if not pairs:
        return None, 'unsupported'
    if 'shortest time' in question:
        selected, subtype = min(pairs, key=lambda item: item[0])[1], 'shortest'
    elif 'longest time' in question:
        selected, subtype = max(pairs, key=lambda item: item[0])[1], 'longest'
    else:
        return None, 'room'
    return [[selected['frame']]], subtype


def is_hit(prediction, row):
    return bool(prediction and all_destination_groups_hit(
        prediction, row['official_answer'],
        unordered='unordered' in row['low_level_category'].lower()))


def old_prediction(row):
    indices = old_by_question[row['question_id']]['frame_indices']
    if not indices or indices == [-1]:
        return None
    return [[index] for index in indices]


methods = {'Ordered Revisitation': revisitation,
           'Unordered Revisitation': revisitation,
           'Interaction Order': simple_interaction_order,
           'Duration Tracking': duration}
report = {}
selected_predictions = {}
for category, method in methods.items():
    category_rows = [row for row in ROWS if row['low_level_category'] == category]
    totals = collections.defaultdict(lambda: collections.Counter())
    for row in category_rows:
        new, subtype = method(row)
        old = old_prediction(row)
        old_hit = is_hit(old, row)
        new_hit = is_hit(new, row)
        counter = totals[subtype]
        counter['tasks'] += 1
        counter['covered'] += new is not None
        counter['old_hits'] += old_hit
        counter['new_hits'] += new_hit
        counter['wins'] += new_hit and not old_hit
        counter['losses'] += old_hit and not new_hit
        eligible = ((category == 'Duration Tracking' and subtype in {'shortest', 'longest'}) or
                    (category == 'Interaction Order' and subtype in
                     {'object', 'picked_receptacle', 'placed_receptacle'}) or
                    (category == 'Ordered Revisitation' and subtype in
                     {'objects', 'picked', 'placed'}) or
                    (category == 'Unordered Revisitation' and subtype in
                     {'objects', 'picked', 'placed'}))
        if eligible and new is not None:
            selected_predictions[row['question_id']] = {
                'question_id': row['question_id'],
                'low_level_category': category,
                'subtype': subtype,
                'frame_indices': [group[0] for group in new],
                'old_hit_audit_only': old_hit,
                'new_hit_audit_only': new_hit,
            }
    combined = sum(totals.values(), collections.Counter())
    report[category] = {'overall': dict(combined),
                        'subtypes': {key: dict(value) for key, value in totals.items()}}

out = ROOT / 'reports/event_rule_testset_audit.json'
out.write_text(json.dumps(report, ensure_ascii=False, indent=2))
(ROOT / 'reports/event_rule_testset_predictions.json').write_text(json.dumps(
    {'method': 'question-blind interaction-event timeline rules',
     'selection_uses_answer_labels': False,
     'answer_labels_used_for_aggregate_audit_only': True,
     'predictions': selected_predictions}, ensure_ascii=False, indent=2))
for category, value in report.items():
    print('\n' + category, value['overall'])
    for subtype, counts in sorted(value['subtypes'].items()):
        if counts.get('covered'):
            print(' ', subtype, counts)
