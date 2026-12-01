"""Use RGB distance estimates and question-specified counts to refine frame selection."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import re

import joblib
import numpy as np
from PIL import Image

from estimate_video_distances import MODEL, inputs
from expand_video_routes import POSITION_TASKS, aligned_events
from phase_decode import action_groups
from submission3_video_metadata import ARCHIVE, ORDINALS, atomic_json, graph_from_record, question_index


def distance_evidence(graph, events, memory, model):
    anchors = [tuple(event[phase]["frame"] if event[phase] else None
                     for phase in ("pick", "place")) for event in events]
    indices = set(range(92, 96))
    for pair in anchors:
        for frame in pair:
            if frame is not None:
                indices.update(min(95, max(0, frame + delta)) for delta in (-1, 0, 1))
    images = {}
    for index in sorted(indices):
        path = memory / f"clip_{index:02d}.jpg"
        if not path.is_file():
            return []
        with Image.open(path) as image:
            images[index] = image.convert("RGB")
    features = inputs(images, anchors)
    valid = [row for row in features if row is not None]
    if not valid:
        return []
    predicted = iter(model.predict(valid))
    end = np.asarray(graph.robot, dtype=float)[[0, 2]] if graph.robot is not None else None
    distances = []
    for index, event in enumerate(events):
        for offset, (phase, role) in enumerate((("pick", "start_receptacle"), ("place", "goal_receptacle"))):
            if features[2 * index + offset] is None:
                continue
            estimate = float(next(predicted))
            point = event.get("estimated_positions", {}).get(role)
            geometry = None
            if point is not None and end is not None:
                geometry = float(np.linalg.norm(np.asarray(point, dtype=float)[[0, 2]] - end))
            distances.append((phase, anchors[index][offset], estimate, geometry))
    return distances


def farthest_frame(task, distances, geometry_weight, margin):
    phase = {23: "pick", 24: "place", 25: "place"}.get(task)
    ranked = []
    for kind, frame, estimate, geometry in distances:
        if phase and kind != phase:
            continue
        if geometry is not None:
            estimate = (1 - geometry_weight) * estimate + geometry_weight * geometry
        ranked.append((estimate, frame))
    ranked.sort(reverse=True)
    if not ranked or (len(ranked) > 1 and ranked[0][0] - ranked[1][0] < margin):
        return None
    return [ranked[0][1]]


def ordered_transfers(groups, count, confidence_floor):
    states = {0: (0., [])}
    for group in groups:
        updated = states.copy()
        for length, (score, sequence) in states.items():
            if length == 2 * count:
                continue
            frame, confidence = group["place" if length % 2 else "pick"]
            if confidence < confidence_floor:
                continue
            candidate = score + math.log(confidence)
            if length + 1 not in updated or candidate > updated[length + 1][0]:
                updated[length + 1] = (candidate, [*sequence, frame])
        states = updated
    return states.get(2 * count, (0., []))[1]


def object_revisit(question, groups, confidence_floor):
    if not (order := re.search(r"the order to revisit them is: (.+)", question.lower())):
        return None
    indices = [ORDINALS.index(word) for word in re.findall(r"[a-z]+", order[1]) if word in ORDINALS]
    if not indices or sorted(indices) != list(range(len(indices))):
        return None
    timeline = ordered_transfers(groups, len(indices), confidence_floor)
    return [timeline[2 * index + 1] for index in indices] if timeline else None


def run(args):
    previous = json.loads(args.baseline.read_text())
    rows = json.loads(args.records.read_text())["episodes"]
    motion = json.loads(args.motion.read_text())
    probabilities = json.loads(args.phases.read_text())
    memory = ARCHIVE / "data/stage_c_video_memory/validation"
    model = joblib.load(MODEL)["model"]

    def episode_evidence(row):
        episode = f"ep_{row['episode_id']}"
        graph = graph_from_record(row, use_evidence=True)
        events = aligned_events(graph)
        prior = {event[kind]["frame"] for event in events for kind in ("pick", "place") if event[kind]}
        groups = action_groups(motion[episode]["p"], probabilities[episode], prior, accept_joint_evidence=True)
        return episode, (distance_evidence(graph, events, memory / episode, model), groups)

    with ThreadPoolExecutor(max_workers=6) as pool:
        episodes = dict(pool.map(episode_evidence, rows))
    questions = question_index()
    configurations = {
        "rgb": (0., .05, .32),
        "rgb-confirmed": (0., .30, .55),
        "rgb-plus-position": (.35, .15, .42),
    }
    for name, (geometry_weight, margin, confidence) in configurations.items():
        predictions = previous.copy()
        changes = 0
        for key, before in previous.items():
            query = questions[key]
            task = int(query["task_id"].split("_")[1])
            distances, groups = episodes[query["ep_id"]]
            if task in POSITION_TASKS:
                frames = farthest_frame(task, distances, geometry_weight, margin)
                reason = "rgb_distance_from_final_view"
            elif task == 60:
                frames = object_revisit(query["question"], groups, confidence)
                reason = "ordered_video_transfers"
            else:
                continue
            if frames and frames != before["frames"]:
                predictions[key] = {**before, "frames": frames, "source": "generated_record",
                                    "decision": "ANSWER", "rule": reason}
                changes += 1
        atomic_json(args.out / name / "predictions.json", predictions)
        print(name, changes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("baseline", "records", "motion", "phases", "out"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    run(parser.parse_args())
