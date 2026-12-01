"""Recompute transfer durations from the clocks visible around pickup and placement."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from submission3_video_metadata import ARCHIVE, atomic_json, graph_from_record, question_index


def minutes(value):
    hour, minute = map(int, value.split(":"))
    return hour * 60 + minute


def visible_clocks(path):
    clocks = defaultdict(dict)
    with path.open() as stream:
        for row in map(json.loads, stream):
            if row.get("visible_time") and not row.get("rejected"):
                clocks[row["episode"]][row["clip_index"]] = minutes(row["visible_time"])
    return clocks


def duration_ranges(graph, clocks):
    durations = []
    for pick, place in zip(graph.picks, graph.places, strict=True):
        if not pick or not place:
            return []
        start, end = pick["start"], place["end"]
        bounds = (max(0, start-1), start, end, min(95, end+1))
        if any(frame not in clocks for frame in bounds):
            return []
        start_before, start_after, end_before, end_after = (clocks[frame] for frame in bounds)
        if not start_before <= start_after <= end_before <= end_after:
            return []
        durations.append((end_before - start_after, end_after - start_before))
    return durations


def select_duration(graphs, clocks, task, certify):
    answers = []
    for graph in graphs:
        intervals = duration_ranges(graph, clocks)
        if len(intervals) < 2:
            return None
        if task == 49:
            selected = max(range(len(intervals)), key=lambda i: sum(intervals[i]))
            unique = all(intervals[selected][0] > upper for i, (_, upper) in enumerate(intervals)
                         if i != selected)
        else:
            selected = min(range(len(intervals)), key=lambda i: sum(intervals[i]))
            unique = all(intervals[selected][1] < lower for i, (lower, _) in enumerate(intervals)
                         if i != selected)
        if certify and not unique:
            return None
        answers.append(graph.frame(selected, "place"))
    return answers[0] if answers and all(frame == answers[0] for frame in answers) else None


def recover(args):
    base = json.loads(args.baseline.read_text())
    clocks = visible_clocks(args.clock)
    graph_sets = []
    for path in args.records:
        graph_sets.append({f"ep_{row['episode_id']}": graph_from_record(row, use_evidence=True)
                           for row in json.loads(path.read_text())["episodes"]})
    questions = question_index()
    predictions = base.copy()
    for key, previous in base.items():
        if previous["original_branch"] != "event_graph_decoder":
            continue
        question = questions[key]
        task = int(question["task_id"].split("_")[1])
        if task not in {49, 51}:
            continue
        ep = question["ep_id"]
        selected = select_duration([graphs[ep] for graphs in graph_sets], clocks[ep], task, args.certify)
        if selected is not None and [selected] != previous["frames"]:
            predictions[key] = {**previous, "frames": [selected], "source": "generated_record",
                                "decision": "ANSWER", "rule": "visible_duration"}
    atomic_json(args.out, predictions)
    print(f"Changed {sum(predictions[key] != base[key] for key in base)} carrying-duration answers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--clock", type=Path, default=ARCHIVE / "data/clock_index_validation.jsonl")
    parser.add_argument("--certify", action="store_true")
    recover(parser.parse_args())
