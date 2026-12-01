"""Reconcile names and transfer roles observed by multiple video readers."""

import argparse
from collections import Counter
import json
from pathlib import Path

from submission3_video_metadata import (ORDINALS, atomic_json, canonical, generated_instruction,
                                        graph_from_record, question_index)

# The matched role can differ from the required output view. For example,
# a question about the object taken from a chair matches the pickup surface.
ROLES = {
    9: ("object_category", "place"), 12: ("start_receptacle", "pick"),
    13: ("goal_receptacle", "place"), 14: ("object_category", "pick"),
    15: ("start_receptacle", "place"), 28: ("object_category", "pick"),
    29: ("object_category", "place"),
}


def transfer_views(graph, task, question):
    instruction = generated_instruction(task, question, graph)
    if not instruction:
        return set()
    target, = instruction["goal_expr"]["inputs"]
    if 36 <= task <= 46:
        index = ORDINALS.index(target["properties"][0]["value"])
        runs = graph.picks if task in {42, 44, 46} else graph.places
        return {runs[index]["frame"]} if index < len(runs) and runs[index] else set()
    name = target["expr_type"] or target["properties"][0]["value"]
    role, phase = ROLES[task]
    runs = graph.picks if phase == "pick" else graph.places
    return {run["frame"] for event, run in zip(graph.meta["events"], runs, strict=True)
            if run is not None and canonical(event.get(role)) == name}


def recover(args):
    old = json.loads(args.baseline.read_text())
    if len(old) != 5866:
        raise ValueError("Expected the full evaluation question list")
    graphs = []
    for path in args.records:
        records = json.loads(path.read_text())["episodes"]
        graphs.append({f"ep_{row['episode_id']}": graph_from_record(row, use_evidence=True) for row in records})
    questions = question_index()
    phases = json.loads(args.stage_evidence.read_text()) if args.stage_evidence else {}
    updated = old.copy()
    for key, prediction in old.items():
        if prediction["original_branch"] != "event_graph_decoder":
            continue
        question = questions[key]
        task = int(question["task_id"].split("_")[1])
        if task not in ROLES and not (args.relative_order and 36 <= task <= 46):
            continue
        pickup = ROLES[task][1] == "pick" if task in ROLES else task in {42, 44, 46}
        phase = 1 if pickup else 2
        local_phases = phases.get(question["ep_id"])
        if prediction["source"] != "fallback":
            if not args.allow_stage_contradictions or not local_phases or len(prediction["frames"]) != 1:
                continue
            frame, = prediction["frames"]
            if (frame < 0 or local_phases[frame][3-phase] < .85 or
                    max(row[phase] for row in local_phases[max(0, frame-1):frame+2]) > .12):
                continue
        views = [transfer_views(record[question["ep_id"]], task, question["question"]) for record in graphs]
        support = Counter(frame for alternatives in views for frame in alternatives)
        if any(support[frame] for frame in prediction["frames"]):
            continue
        compatible = [frame for frame, count in support.items() if count >= args.minimum_agreement]
        if len(compatible) == 1:
            if local_phases and local_phases[compatible[0]][phase] < .72:
                continue
            updated[key] = {**prediction, "frames": compatible, "source": "generated_record",
                            "decision": "ANSWER", "rule": "visually_confirmed_transfer_role"}
    atomic_json(args.out, updated)
    print(f"Updated {sum(updated[key] != old[key] for key in old)} named transfer answers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--records", type=Path, nargs="+", required=True)
    parser.add_argument("--minimum-agreement", type=int, default=2)
    parser.add_argument("--relative-order", action="store_true")
    parser.add_argument("--stage-evidence", type=Path)
    parser.add_argument("--allow-stage-contradictions", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.minimum_agreement <= len(args.records):
        parser.error("At least two independent video records must agree")
    if args.allow_stage_contradictions and not args.stage_evidence:
        parser.error("Changing a recorded view requires visual action phase evidence")
    recover(args)
