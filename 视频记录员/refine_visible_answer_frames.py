"""Choose a view within the same recorded interaction when the target is clearer."""

import argparse
import json
from pathlib import Path

from calibrate_visual_metadata import read_facts
from submission3_video_metadata import ARCHIVE, atomic_json, canonical, graph_from_record, question_index

OUTPUT_ROLES = {
    5: ("object_category", "place"), 7: ("start_receptacle", "pick"), 8: ("goal_receptacle", "place"),
    9: ("object_category", "place"), 12: ("start_receptacle", "pick"),
    13: ("goal_receptacle", "place"), 14: ("start_receptacle", "pick"), 15: ("object_category", "place"),
    26: ("start_receptacle", "pick"), 27: ("goal_receptacle", "place"),
    28: ("start_receptacle", "pick"), 29: ("goal_receptacle", "place"),
}


def visible_frames(facts, name, minimum_area, maximum_depth):
    scores = {}
    for index, views in enumerate(facts):
        matches = [(area, depth) for label, x, y, area, depth in views
                   if canonical(label) == name and .08 <= x <= .92 and .18 <= y <= .94
                   and area >= minimum_area and depth <= maximum_depth]
        if matches:
            scores[index] = max(area / max(.2, depth) for area, depth in matches)
    return scores


def frame_for_view(graph, task, chosen, facts, radius, maximum_depth):
    role, stage = OUTPUT_ROLES.get(task, ("object_category", "place"))
    runs = graph.picks if stage == "pick" else graph.places
    candidates = [(picture, canonical(event.get(role)))
                  for event, picture in zip(graph.meta["events"], runs, strict=True)
                  if picture and picture["frame"] == chosen and event.get(role)]
    if len(candidates) != 1:
        return None
    event, name = candidates[0]
    close = visible_frames(facts, name, .012, maximum_depth)
    if chosen in close:
        return None
    eligible = [frame for frame in range(max(event["start"], chosen-radius), min(event["end"], chosen+radius)+1)
                if frame in close and sum(index in close for index in range(frame-1,frame+2)) >= 2]
    return max(eligible, key=lambda frame: (close[frame], -abs(frame-chosen))) if eligible else None


def refine(args):
    previous = json.loads(args.baseline.read_text())
    base_records = json.loads(args.records.read_text())["episodes"]
    graphs = {f"ep_{row['episode_id']}": graph_from_record(row, use_evidence=True) for row in base_records}
    files = ARCHIVE / "data/stage_c_video_memory/validation"
    facts = {episode: read_facts(files / episode / "observations.jsonl")[1] for episode in graphs}
    questions = question_index()
    output = previous.copy()
    for key, old in previous.items():
        if old["original_branch"] != "event_graph_decoder" or old["source"] != "generated_record":
            continue
        if len(old["frames"]) != 1 or old["frames"][0] < 0:
            continue
        question = questions[key]
        task = int(question["task_id"].split("_")[1])
        if task not in OUTPUT_ROLES and not 16 <= task <= 20:
            continue
        ep = question["ep_id"]
        frame = frame_for_view(graphs[ep], task, old["frames"][0], facts[ep], args.radius, args.maximum_depth)
        if frame is not None:
            output[key] = {**old, "frames": [frame], "rule": f"{old['rule']}_visible_view"}
    atomic_json(args.out, output)
    print(f"Refined {sum(output[key] != old for key, old in previous.items())} same-interaction views", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--radius", type=int, choices=(1, 2), default=1)
    parser.add_argument("--maximum-depth", type=float, default=1.5)
    refine(parser.parse_args())
