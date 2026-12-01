"""Reconcile answers when independent video records support the same frames."""

import argparse
import json
from pathlib import Path

from submission3_video_metadata import (ATTRIBUTE_FIELDS, atomic_json, canonical, generated_instruction,
                                        graph_from_record, property_label, question_index)


def recorded_property(graphs, number, question, frame, same_object):
    attribute = ATTRIBUTE_FIELDS[number-16]
    query = generated_instruction(number, question, graphs[0])
    if not query:
        return False
    target, = query["goal_expr"]["inputs"][0]["properties"]
    observed = []
    for graph in graphs:
        supported = [event for event, place in zip(graph.meta["events"], graph.places, strict=True)
                     if place and place["frame"] == frame
                     and property_label(attribute, event.get(attribute)) == target["value"]]
        if len(supported) != 1:
            return False
        observed.append(canonical(supported[0].get("object_category")))
    return not same_object or (bool(observed[0]) and len(set(observed)) == 1)


def recover(baseline, specialist, reviewer, output, unresolved_only, appearance_only,
            other_readers=(), all_event_types=False, record_files=(), same_object=False,
            protect_supported=False):
    previous, *readings = [json.loads(path.read_text())
                           for path in (baseline, specialist, reviewer, *other_readers)]
    if len(previous) != 5866 or any(previous.keys() != record.keys() for record in readings):
        raise ValueError("Expected aligned full evaluation runs")
    task_max = 17 if appearance_only else 20
    questions = {} if all_event_types else question_index()
    graphs = [{f"ep_{row['episode_id']}": graph_from_record(row, use_evidence=True)
               for row in json.loads(path.read_text())["episodes"]} for path in record_files]
    updated = previous.copy()
    changes = 0
    for qid, old in previous.items():
        if old["original_branch"] != "event_graph_decoder":
            continue
        if not all_event_types:
            task = int(questions[qid]["task_id"].split("_")[1])
            if not 16 <= task <= task_max:
                continue
        if unresolved_only and old["source"] != "fallback":
            continue
        supported = [record[qid] for record in readings]
        selected = supported[1]
        frames = selected["frames"]
        if (frames and -1 not in frames and frames != old["frames"] and all(
                entry["source"] == "generated_record" and entry["decision"] == "ANSWER"
                and entry["frames"] == frames for entry in supported)):
            if graphs:
                question = questions[qid]
                observed = [graph[question["ep_id"]] for graph in graphs]
                if len(frames) != 1 or not recorded_property(observed, task, question["question"], frames[0], same_object):
                    continue
                if protect_supported and len(old["frames"]) == 1 and sum(
                    recorded_property([graph], task, question["question"], old["frames"][0], False)
                    for graph in observed
                ) >= 2:
                    continue
            updated[qid] = selected
            changes += 1
    atomic_json(output, updated)
    print(f"Updated {changes} answers with agreement between {len(readings)} video recordings", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--specialist", type=Path, required=True)
    parser.add_argument("--reviewer", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--unresolved-only", action="store_true")
    parser.add_argument("--appearance-only", action="store_true")
    parser.add_argument("--all-event-types", action="store_true")
    parser.add_argument("--additional-readers", nargs="+", type=Path, default=[])
    parser.add_argument("--record-files", nargs="+", type=Path, default=[])
    parser.add_argument("--same-object", action="store_true")
    parser.add_argument("--protect-supported", action="store_true")
    args = parser.parse_args()
    if args.appearance_only and args.all_event_types:
        parser.error("Use one task selection")
    if args.record_files and (args.all_event_types or len(args.record_files) != len(args.additional_readers)+2):
        parser.error("Property verification takes one event recording for each prediction input")
    if (args.same_object or args.protect_supported) and not args.record_files:
        parser.error("Visual evidence checks require event recordings")
    recover(args.baseline, args.specialist, args.reviewer, args.out, args.unresolved_only,
            args.appearance_only, args.additional_readers, args.all_event_types,
            args.record_files, args.same_object, args.protect_supported)
