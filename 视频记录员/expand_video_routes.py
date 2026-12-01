"""Route additional FindingDory questions through the video-derived record."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

from calibrate_visual_metadata import read_facts
from predict_replacement import as_event, farthest, find_moved_object, find_static, repeat_visit, unhandled_visible_target
from submission3_video_metadata import (ARCHIVE, atomic_json, can_decode_spatial, canonical, decode_with_generated_labels,
                                        generated_instruction, graph_from_record, question_index)

STATIC_TASKS = {1, 2}
NEGATIVE_TASKS = {4, 6, 10, 11}
REVISIT_TASKS = {56, 58, 59, 60}
ORDINAL_TASKS = {26, 27, 31, 32, 33, 34, 35}
RECORD_TASKS = {9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 28, 29, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 54, 55}
POSITION_TASKS = {21, 23, 24, 25}


def elapsed(clock):
    hour, minute = map(int, clock.split(":"))
    return hour * 60 + minute


def read_clocks(path):
    clocks = defaultdict(dict)
    with path.open() as source:
        for row in map(json.loads, source):
            if row.get("visible_time") and not row.get("rejected"):
                clocks[row["episode"]][row["clip_index"]] = elapsed(row["visible_time"])
    return clocks


def time_view(task, question, events, clocks):
    stamp = re.search(r"\bat (\d{1,2}:\d{2}) yesterday$", question)
    if not stamp or not clocks:
        return None
    time = elapsed(stamp[1])
    if task == 47:
        frames = {i for event in events for phase in ("pick", "place") if event[phase]
                  for i in range(event[phase]["start"], event[phase]["end"]+1) if i in clocks}
        if not frames:
            return None
        frame = min(frames, key=lambda index: (abs(clocks[index] - time), index))
        return [frame] if abs(clocks[frame] - time) <= 2 else None
    assigned = []
    for event in events:
        begin, end = event["pick"], event["place"]
        if not begin or not end or begin["start"] >= end["end"]:
            continue
        observed = [clocks[i] for i in range(begin["start"], end["end"]+1) if i in clocks]
        if observed and observed[0] <= time <= observed[-1]:
            assigned.append([end["frame"]])
    return assigned[0] if len(assigned) == 1 else None


def aligned_events(graph):
    events = []
    for event, pick, place, start, goal in zip(graph.meta["events"], graph.picks, graph.places,
                                               graph.starts, graph.goals, strict=True):
        view = as_event(event)
        view.update(pick=pick or view["pick"], place=place or view["place"])
        identities = dict(event.get("estimated_entities", {}))
        identities.setdefault("start_receptacle", start["object_name"])
        identities.setdefault("goal_receptacle", goal["object_name"])
        view["estimated_entities"] = identities
        events.append(view)
    return events


def longest_room_view(tracks):
    def stretches(frames):
        result = []
        for frame in sorted(frames):
            if not result or frame != result[-1][-1] + 4:
                result.append([])
            result[-1].append(frame)
        return result

    runs = [(len(frames), max(stretches(frames), key=len)) for frames in tracks if frames]
    if not runs:
        return None
    _, longest = max(runs, key=lambda pair: (pair[0], len(pair[1])))
    return [longest[len(longest)//2]]


def nearby_recorded_object(question, full_views):
    request = re.fullmatch(r"navigate to (?:a|an) (.+)", question)
    if not request or not full_views:
        return None
    name = canonical(request[1])
    visible = {}
    for frame, facts in enumerate(full_views):
        scores = [area / (1 + min(depth, 4.)) for label, x, y, area, depth in facts
                  if canonical(label) == name and .10 < x < .90 and .10 < y < .94 and area >= .004]
        if scores:
            visible[frame] = max(scores)
    stable = [frame for frame in visible if any(i in visible for i in (frame-2, frame-1, frame+1, frame+2))]
    return [max(stable, key=visible.__getitem__)] if stable else None


def propose(query, graph, events, clocks, object_names, furniture, full_views=None):
    task_id = query["task_id"]
    task = int(task_id.split("_")[1])
    question = query["question"].lower().removeprefix("the robot's goal is: ").strip().rstrip(".")
    seen = graph.meta.get("visually_seen_categories", {})
    if task in STATIC_TASKS:
        moved = find_moved_object(question, events) if task == 1 else None
        return moved or find_static(question, seen) or nearby_recorded_object(question, full_views), "visible_entity"
    if task in NEGATIVE_TASKS:
        return unhandled_visible_target(events, question, seen, object_names, furniture), "visible_noninteraction"
    if task == 3:
        eligible = [event[phase]["frame"] for event in events for phase in ("pick", "place") if event[phase]]
        return [eligible[0]] if eligible else None, "observed_receptacle"
    if task in REVISIT_TASKS:
        return repeat_visit(events, question, use_requested_order=True), "observed_revisit"
    if task in POSITION_TASKS:
        return farthest(events, question, graph.robot), "visual_position"
    if task in {47, 48}:
        return time_view(task, question, events, clocks), "interaction_clock"
    if task == 50:
        return longest_room_view(graph.meta.get("room_tracks", [])), "room_stay_from_video"
    if task in ORDINAL_TASKS | RECORD_TASKS and graph.objects and can_decode_spatial(task, graph):
        instruction = generated_instruction(task, question, graph, use_candidates=True, joint_between=True)
        if instruction:
            groups, subtype = decode_with_generated_labels(graph, task_id, task, instruction, use_candidates=True)
            if groups:
                return [group[0] for group in groups], subtype
    return None, "insufficient_video_evidence"


def verified_replacement(task, current, frames, phases, compare_temporal=False):
    if task == 48:
        if len(frames) != 1:
            return False
        candidate = frames[0]
        confidence = phases[candidate][2]
        if confidence >= .80:
            return True
        if not compare_temporal or len(current) != 1:
            return False
        prior = phases[current[0]][2]
        neighborhood = max(row[2] for row in phases[max(0, candidate-1):candidate+2])
        return ((prior <= .35 and confidence >= .25 and confidence-prior >= .10)
                or (prior <= .25 and neighborhood >= .65))
    if task not in ORDINAL_TASKS or len(current) != 1 or len(frames) != 1:
        return False
    stage = 1 if task in {26, 32, 34} else 2
    old, new = current[0], frames[0]
    return (abs(old-new) >= 3 and phases[old][3-stage] >= .85 and phases[new][stage] >= .92
            and max(row[stage] for row in phases[max(0, old-1):old+2]) <= .12)


def run(args):
    import joblib

    old = json.loads(args.baseline.read_text())
    questions = question_index()
    if len(old) != 5866 or not old.keys() <= questions.keys():
        raise ValueError("Expected the complete 5,866-question evaluation")
    records = json.loads(args.records.read_text())["episodes"]
    graphs = {f"ep_{row['episode_id']}": graph_from_record(row, use_evidence=True) for row in records}
    events = {name: aligned_events(graph) for name, graph in graphs.items()}
    memory = ARCHIVE / "data/stage_c_video_memory/validation"
    all_views = {name: read_facts(memory / name / "observations.jsonl")[1] for name in graphs} if args.all_visible_frames else {}
    clocks = read_clocks(args.clock)
    phases = json.loads(args.action_phases.read_text()) if args.action_phases else {}
    roles = joblib.load(args.vocabulary)["roles"]
    object_names = set(roles["object_category"]["vocabulary"])
    furniture = set(roles["start_receptacle"]["vocabulary"]) | set(roles["goal_receptacle"]["vocabulary"])
    categories = defaultdict(Counter)
    updated = old.copy()
    for key, before in old.items():
        if before["original_branch"] == "event_graph_decoder":
            continue
        query = questions[key]
        episode, task = query["ep_id"], query["task_id"]
        tallies = categories[task]
        tallies["previously_excluded"] += 1
        frames, explanation = propose(query, graphs[episode], events[episode], clocks[episode], object_names,
                                      furniture, all_views.get(episode))
        if not frames or any(type(frame) is not int or not 0 <= frame < 96 for frame in frames):
            continue
        tallies["available_from_record"] += 1
        if before["frames"] and -1 not in before["frames"]:
            if args.unanswered_only:
                continue
            if args.action_phases and not verified_replacement(int(task.split("_")[1]), before["frames"], frames,
                                                               phases[episode], args.compare_temporal):
                continue
        updated[key] = {**before, "frames": frames, "source": "generated_record", "decision": "ANSWER",
                        "rule": explanation}
        tallies["uses_record"] += 1
        tallies["changed_frames"] += frames != before["frames"]
    atomic_json(args.out, updated)
    policy = "unanswered" if args.unanswered_only else "verified_stage" if args.action_phases else "all_evidence"
    atomic_json(args.out.with_name("expanded-routes.json"), {"policy": policy,
                "total_using_record": sum(row["source"] == "generated_record" for row in updated.values()),
                "by_task": {task: dict(counts) for task, counts in categories.items()}})
    print(f"Video record covers {sum(c['available_from_record'] for c in categories.values())}/2196 previously excluded questions. "
          f"Used for {sum(c['uses_record'] for c in categories.values())} additional answers.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clock", type=Path, default=ARCHIVE / "data/clock_index_validation.jsonl")
    parser.add_argument("--vocabulary", type=Path,
                        default=Path(__file__).resolve().parent / "输出/离线小测/visual_calibration.joblib")
    parser.add_argument("--unanswered-only", action="store_true")
    parser.add_argument("--action-phases", type=Path,
                        help="Require independent action evidence before replacing an existing answer")
    parser.add_argument("--all-visible-frames", action="store_true")
    parser.add_argument("--compare-temporal", action="store_true")
    run(parser.parse_args())
