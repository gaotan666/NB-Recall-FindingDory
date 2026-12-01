"""Recover original metadata fallbacks using the video phase detector."""

import argparse
import json
from pathlib import Path
import re

from check_reader_regressions import fill_abstentions
from submission3_video_metadata import atomic_json, graph_from_record, interaction_index, question_index

BETWEEN = re.compile(r"between the interactions with (.+?) and (.+?)\.?$", re.IGNORECASE)
PICK_TASKS = {7, 12, 14, 26, 28, 42, 44, 46}
PLACE_TASKS = {5, 8, 9, 13, 15, 27, 29, 36, 37, 38, 39, 40, 41, 43, 45, 49, 51}
REVISIT_PHASES = {52: 1, 53: 2, 54: 2, 55: 1}


def visible_stage_conflict(task, old, new, visual_phases, motion=None):
    if task in PICK_TASKS:
        stage = 1
    elif task in PLACE_TASKS:
        stage = 2
    else:
        return False
    before, after = old["frames"], new["frames"]
    if len(before) != 1 or len(after) != 1 or min(before[0], after[0]) < 0:
        return False
    a, b = before[0], after[0]
    if abs(a - b) < 3:
        return False
    neighbors = visual_phases[max(0, a-1):min(96, a+2)]
    if max(row[stage] for row in neighbors) > .10 or visual_phases[b][stage] < .92:
        return False
    if visual_phases[a][3-stage] >= .85:
        return True
    return bool(motion and visual_phases[a][0] >= .99 and motion[b] >= .95
                and max(motion[max(0, a-1):min(96, a+2)]) <= .10)


def revisit_stage_conflict(task, before, after, phases):
    stage = REVISIT_PHASES.get(task)
    if stage is None or not before or not after or min(*before, *after) < 0:
        return False
    removed = set(before) - set(after)
    added = set(after) - set(before)
    # A new still from the same encounter does not establish a conflicting action.
    if not removed or any(abs(frame - other) < 3 for frame in removed for other in after):
        return False
    return (all(phases[frame][3-stage] >= .88 and max(
        row[stage] for row in phases[max(0, frame-1):min(96, frame+2)]) <= .10 for frame in removed)
        and all(phases[frame][stage] >= .93 for frame in added))


def recover(baseline, alternative, records, output, use_proven_between, abstention_reader,
            stage_evidence, motion_evidence, require_conflict=False, revisit_only=False):
    old = json.loads(baseline.read_text())
    new = json.loads(alternative.read_text())
    if len(old) != 5866 or old.keys() != new.keys():
        raise ValueError("Expected the same full question set")
    graphs = {}
    if use_proven_between:
        graphs = {f"ep_{row['episode_id']}": graph_from_record(row, use_evidence=True)
                  for row in json.loads(records.read_text())["episodes"]}
    phases = json.loads(stage_evidence.read_text()) if stage_evidence else {}
    motion = json.loads(motion_evidence.read_text()) if motion_evidence else {}
    questions = question_index() if phases else {}
    repaired = old.copy()
    for qid, previous in old.items():
        candidate = new[qid]
        if not (previous["original_branch"] == "event_graph_decoder"
                and candidate["source"] == "generated_record" and candidate["decision"] == "ANSWER"):
            continue
        episode = qid.split(":", 1)[0]
        if revisit_only:
            task = int(questions[qid]["task_id"].split("_")[1])
            if not revisit_stage_conflict(task, previous["frames"], candidate["frames"], phases[episode]):
                continue
        elif require_conflict or previous["source"] != "fallback":
            if not phases:
                continue
            task = int(questions[qid]["task_id"].split("_")[1])
            if not visible_stage_conflict(task, previous, candidate, phases[episode],
                                          motion.get(episode, {}).get("p")):
                continue
        if match := BETWEEN.search(previous["question"]):
            if not use_proven_between:
                continue
            graph = graphs[episode]
            left, right = (interaction_index(graph, part.lower(), use_candidates=True)
                           for part in match.groups())
            if left is None or right is None or right-left != 2:
                continue
        repaired[qid] = candidate
    if abstention_reader:
        partner = json.loads(abstention_reader.read_text())
        repaired = fill_abstentions(repaired, partner)
    atomic_json(output, repaired)
    print(f"Updated {sum(repaired[qid] != old[qid] for qid in old)} original fallbacks", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--phase-predictions", type=Path, required=True)
    parser.add_argument("--phase-records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--prove-between", action="store_true")
    parser.add_argument("--abstention-reader", type=Path)
    parser.add_argument("--stage-evidence", type=Path)
    parser.add_argument("--motion-evidence", type=Path)
    parser.add_argument("--require-stage-conflict", action="store_true")
    parser.add_argument("--revisit-only", action="store_true")
    args = parser.parse_args()
    if (args.require_stage_conflict or args.revisit_only) and not args.stage_evidence:
        parser.error("Phase conflict checks require --stage-evidence")
    recover(args.baseline, args.phase_predictions, args.phase_records, args.out,
            args.prove_between, args.abstention_reader, args.stage_evidence, args.motion_evidence,
            args.require_stage_conflict, args.revisit_only)
