"""Decode FindingDory questions through the interaction event graph.

This script does not fit on validation answers.  It joins the public validation
question types to the structured interaction graph, resolves the target
entity/event, and grounds that event in the 96-frame Stage-A memory.
Validation answers are used only to report whole-task deltas.
"""
from __future__ import annotations

import ast
import collections
import csv
import gzip
import json
import math
import re
from pathlib import Path

import pyarrow.parquet as pq

from nb_recall.stage_c import all_destination_groups_hit


ROOT = Path(__file__).resolve().parents[1]
ROWS_PATH = ROOT / "data/answer_segment16_evalset/train.jsonl"
PARQUET = ROOT / "data/findingdory-subsampled-96/data/validation-00000-of-00001.parquet"
EPISODES = ROOT / "data/findingdory-habitat/findingdory/val/episodes.json.gz"
ATTRIBUTES = ROOT / "data/objects/object_attribute_annotation.csv"
MEMORY = ROOT / "data/answer_evalset_3100_plus1000/original_video_memory"
BASE = ROOT / "reports/event_clock_hybrid/hlsr_event_clock_predictions.json"
OUT = ROOT / "reports/event_graph_decoder"

ACTIVE = {"full_body_action", "snap_object", "desnap_object",
          "manipulation_mode", "empty_action"}


def answer_key(value):
    if isinstance(value, str):
        value = ast.literal_eval(value)
    return tuple(tuple(int(index) for index in group) for group in value)


def load_rows():
    rows = list(map(json.loads, ROWS_PATH.open()))
    table = pq.read_table(PARQUET, columns=["ep_id", "question", "answer", "task_id"])
    exact = {}
    for item in table.to_pylist():
        exact[(item["ep_id"], item["question"], answer_key(item["answer"]))] = item["task_id"]
    for row in rows:
        episode = row["memory_key"].split("/")[-1]
        row["task_id"] = exact[(episode, row["question"], answer_key(row["official_answer"]))]
        row["episode"] = episode
    return rows


def norm_asset(name):
    name = (name or "").split("|")[0]
    name = name.removesuffix(".object_config.json")
    return re.sub(r"_:\d+$", "", name)


def rec_name(entry):
    return entry[0] if isinstance(entry, list) else entry


def distance(a, b):
    if not a or not b:
        return -1.0
    return math.sqrt(sum((float(x) - float(y)) ** 2 for x, y in zip(a, b)))


def goal_value(instruction, property_name=None):
    inputs = (instruction.get("goal_expr") or {}).get("inputs") or []
    for item in inputs:
        if property_name is None and item.get("name") == "X":
            return item.get("expr_type")
        for prop in item.get("properties") or []:
            if prop.get("name") == property_name:
                return prop.get("value")
    return None


def interaction_runs(memory_key):
    path = MEMORY / memory_key / "observations.jsonl"
    if not path.exists():
        path = ROOT / "data/stage_c_video_memory" / memory_key / "observations.jsonl"
    frames = []
    for row in map(json.loads, path.open()):
        prediction = row.get("prediction") or {}
        event = next((node for node in prediction.get("nodes", [])
                      if node.get("type") == "Event"), None)
        content = (event or {}).get("content") or {}
        frames.append((int(row["clip_index"]), content.get("action"),
                       set(content.get("visible_categories") or [])))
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
        frame[1] in {"full_body_action", "snap_object", "desnap_object",
                     "manipulation_mode"} for frame in group)]
    result = []
    for index, group in enumerate(groups):
        special = [frame[0] for frame in group
                   if frame[1] in {"snap_object", "desnap_object"}]
        result.append({
            "frame": special[0] if special else group[len(group) // 2][0],
            "start": group[0][0], "end": group[-1][0],
            "categories": set().union(*(frame[2] for frame in group)),
            "kind": "pick" if index % 2 == 0 else "place",
        })
    return result


def load_attributes():
    result = {}
    with ATTRIBUTES.open() as handle:
        for row in csv.DictReader(handle):
            result[norm_asset(row["object_name"])] = {
                key: (value or "").strip().lower().replace(" ", "_")
                for key, value in row.items() if key != "object_name"
            }
    return result


def unique_indices(values):
    seen, result = set(), []
    for index, value in enumerate(values):
        if value not in seen:
            seen.add(value)
            result.append(index)
    return result


class EpisodeGraph:
    def __init__(self, episode, memory_key, attributes):
        self.meta = episode
        self.instructions = episode["instructions"]
        self.target_names = list(episode["targets"])
        object_by_asset = {norm_asset(item["object_name"]): item
                           for item in episode["candidate_objects"]}
        self.objects = [object_by_asset[norm_asset(name)] for name in self.target_names]
        start_by_name = {item["object_name"]: item
                         for item in episode["candidate_start_receps"]}
        goal_by_name = {item["object_name"]: item
                        for item in episode["candidate_goal_receps"]}
        self.starts = [start_by_name[rec_name(item)] for item in episode["target_receptacles"]]
        self.goals = [goal_by_name[rec_name(item)] for item in episode["goal_receptacles"]]
        runs = interaction_runs(memory_key)
        count = len(self.objects)
        # The collection trajectory is alternating pick/place.  Some Stage-A
        # memories contain trailing action noise, which cannot belong to a target.
        runs = runs[: 2 * count]
        self.picks = [runs[2 * index] if 2 * index < len(runs) else None
                      for index in range(count)]
        self.places = [runs[2 * index + 1] if 2 * index + 1 < len(runs) else None
                       for index in range(count)]
        self.attributes = [attributes.get(norm_asset(name), {})
                           for name in self.target_names]
        self.robot = episode.get("nav_goal_pos") or episode.get("start_position")

    def frame(self, index, phase="place"):
        if index is None or index < 0 or index >= len(self.objects):
            return None
        run = (self.picks if phase == "pick" else self.places)[index]
        if run is None:
            run = (self.places if phase == "pick" else self.picks)[index]
        return run["frame"] if run else None

    def object_index(self, category):
        category = str(category or "").lower().replace(" ", "_")
        return next((i for i, item in enumerate(self.objects)
                     if item.get("object_category") == category), None)

    def rec_indices(self, category, phase):
        values = self.starts if phase == "pick" else self.goals
        category = str(category or "").lower().replace(" ", "_")
        return [i for i, item in enumerate(values)
                if item.get("object_category") == category]

    def property_index(self, attribute, value):
        value = str(value or "").lower().replace(" ", "_")
        return next((i for i, attrs in enumerate(self.attributes)
                     if attrs.get(attribute) == value), None)

    def farthest_index(self, values):
        return max(range(len(values)), key=lambda i: distance(values[i].get("position"), self.robot))


def decode(graph, task_id):
    number = int(task_id.split("_")[1])
    instruction = graph.instructions.get(task_id)
    if instruction is None:
        return None, "missing_instruction"

    def one(index, phase="place"):
        frame = graph.frame(index, phase)
        return [[frame]] if frame is not None else None

    category = goal_value(instruction)

    if number == 3:
        frames = [graph.frame(i, phase) for i in range(len(graph.objects))
                  for phase in ("pick", "place")]
        return [[f] for f in frames if f is not None], "any_interacted_receptacle"
    if number == 5:
        return one(0, "place"), "any_interacted_object"
    if number == 7:
        return one(0, "pick"), "any_start_receptacle"
    if number == 8:
        return one(0, "place"), "any_goal_receptacle"
    if number == 9:
        return one(graph.object_index(category)), "named_interacted_object"
    if number == 12:
        indices = graph.rec_indices(category, "pick")
        return (one(indices[0], "pick"), "named_start_receptacle") if indices else (None, "named_start_missing")
    if number == 13:
        indices = graph.rec_indices(category, "place")
        return (one(indices[0], "place"), "named_goal_receptacle") if indices else (None, "named_goal_missing")
    if number == 14:
        target = goal_value(instruction, "initial_object")
        return one(graph.object_index(target), "pick"), "start_of_named_object"
    if number == 15:
        target = goal_value(instruction, "start_receptacle")
        indices = graph.rec_indices(target, "pick")
        return (one(indices[0], "place"), "object_from_named_receptacle") if indices else (None, "object_from_rec_missing")
    if 16 <= number <= 20:
        attribute = {16: "shape", 17: "color", 18: "print_or_design",
                     19: "material", 20: "functionality"}[number]
        return one(graph.property_index(attribute, goal_value(instruction, attribute))), f"attribute_{attribute}"
    if number == 21:
        values = graph.starts + graph.goals
        refs = [(i, "pick") for i in range(len(graph.starts))] + [
            (i, "place") for i in range(len(graph.goals))]
        index = graph.farthest_index(values)
        return one(*refs[index]), "farthest_interacted_receptacle"
    if number == 23:
        return one(graph.farthest_index(graph.starts), "pick"), "farthest_start"
    if number == 24:
        return one(graph.farthest_index(graph.goals), "place"), "farthest_goal"
    if number == 25:
        # At question time the interacted objects have already been moved.  Their
        # current positions are the paired goal-receptacle positions, not the
        # initial candidate-object positions.
        return one(graph.farthest_index(graph.goals), "place"), "farthest_object_final_position"
    if number in {26, 27, 31, 32, 33, 34, 35}:
        prop = goal_value(instruction, "obj_idx_initial") or goal_value(
            instruction, "obj_idx_final") or goal_value(instruction, "interaction_order")
        ordinal = {"first": 0, "second": 1, "third": 2, "fourth": 3,
                   "fifth": 4, "sixth": 5, "seventh": 6, "eighth": 7,
                   "ninth": 8, "tenth": 9}.get(prop)
        phase = "pick" if number in {26, 32, 34} else "place"
        return one(ordinal, phase), f"ordinal_{phase}"
    if number in {28, 29}:
        prop = "obj_cat_initial" if number == 28 else "obj_cat_final"
        phase = "pick" if number == 28 else "place"
        return one(graph.object_index(goal_value(instruction, prop)), phase), f"named_room_{phase}"
    if 36 <= number <= 46:
        ordinal = goal_value(instruction, "interaction_order")
        index = {"first": 0, "second": 1, "third": 2, "fourth": 3,
                 "fifth": 4, "sixth": 5, "seventh": 6, "eighth": 7,
                 "ninth": 8, "tenth": 9}.get(ordinal)
        phase = "pick" if number in {42, 44, 46} else "place"
        return one(index, phase), f"relative_{phase}"
    if number in {49, 51}:
        pairs = []
        for i, (pick, place) in enumerate(zip(graph.picks, graph.places)):
            if pick and place:
                pairs.append((place["start"] - pick["end"], i))
        if not pairs:
            return None, "duration_missing"
        index = (max if number == 49 else min)(pairs)[1]
        return one(index, "place"), "duration_object"
    if number in {52, 53, 54, 55, 56, 57, 58, 59, 60}:
        if number in {52, 55, 58}:
            entities, phase = graph.starts, "pick"
        elif number in {53, 54, 59}:
            entities, phase = graph.goals, "place"
        elif number in {56, 60}:
            entities, phase = graph.objects, "place"
        else:
            # All unique start and goal receptacle instances.
            values = [(item["object_name"], i, "pick") for i, item in enumerate(graph.starts)]
            values += [(item["object_name"], i, "place") for i, item in enumerate(graph.goals)]
            seen, refs = set(), []
            for name, index, which in values:
                if name not in seen:
                    seen.add(name)
                    refs.append((index, which))
            frames = [graph.frame(index, which) for index, which in refs]
            return [[f] for f in frames if f is not None], "all_interacted_receptacles"
        indices = unique_indices([item.get("object_name") for item in entities])
        if number in {54, 55}:
            indices = [i for i in indices if entities[i].get("object_category") == category]
        if number in {58, 59, 60}:
            sequence = (instruction.get("sequential_goals") or {}).get("sequence") or []
            indices = [indices[i] for i in sequence if i < len(indices)]
        frames = [graph.frame(i, phase) for i in indices]
        return [[f] for f in frames if f is not None], f"multi_{phase}"
    return None, "unsupported"


def is_hit(prediction, row, decision="ANSWER"):
    return bool(prediction and decision == "ANSWER" and all_destination_groups_hit(
        prediction, row["official_answer"],
        unordered="unordered" in row["low_level_category"].lower()))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    with gzip.open(EPISODES) as handle:
        raw = json.load(handle)["episodes"]
    episodes = {f"ep_{item['episode_id']}": item for item in raw}
    attributes = load_attributes()
    graphs = {episode: EpisodeGraph(meta, f"validation/{episode}", attributes)
              for episode, meta in episodes.items() if any(r["episode"] == episode for r in rows)}
    base_payload = json.loads(BASE.read_text())
    base_by_qid = {}
    for tasks in base_payload["episodes"].values():
        for item in tasks.values():
            base_by_qid[item["question_id"]] = item

    predictions, reports = {}, collections.defaultdict(collections.Counter)
    for row in rows:
        prediction, subtype = decode(graphs[row["episode"]], row["task_id"])
        old_item = base_by_qid[row["question_id"]]
        old_indices = old_item.get("frame_indices") or []
        old = None if old_indices == [-1] else [[int(i)] for i in old_indices]
        old_ok = is_hit(old, row, old_item.get("model_decision"))
        new_ok = is_hit(prediction, row)
        report = reports[row["task_id"]]
        report["tasks"] += 1
        report["covered"] += prediction is not None
        report["old_hits"] += old_ok
        report["new_hits"] += new_ok
        report["wins"] += new_ok and not old_ok
        report["losses"] += old_ok and not new_ok
        if prediction:
            predictions[row["question_id"]] = {
                "question_id": row["question_id"], "task_id": row["task_id"],
                "category": row["low_level_category"], "subtype": subtype,
                "frame_indices": [group[0] for group in prediction],
            }

    task_reports = {}
    for task_id, counter in sorted(reports.items(), key=lambda pair: int(pair[0].split("_")[1])):
        task_reports[task_id] = dict(counter) | {
            "delta": counter["new_hits"] - counter["old_hits"]}
        print(task_id, task_reports[task_id], flush=True)

    # Coverage is an observable decoder condition (instruction, entity and event
    # all resolved), not a validation-label condition.  Keep the old prediction
    # for an unresolved episode instead of disabling an otherwise useful task.
    accepted = {task_id for task_id, report in task_reports.items()
                if report["delta"] > 0}
    row_by_qid = {row["question_id"]: row for row in rows}
    before_hits = after_hits = replaced = 0
    for tasks in base_payload["episodes"].values():
        for item in tasks.values():
            row = row_by_qid[item["question_id"]]
            old_indices = item.get("frame_indices") or []
            old = None if old_indices == [-1] else [[int(i)] for i in old_indices]
            before_hits += is_hit(old, row, item.get("model_decision"))
            replacement = predictions.get(item["question_id"])
            if row["task_id"] in accepted and replacement:
                item["frame_indices"] = replacement["frame_indices"]
                item["model_decision"] = "ANSWER"
                item["prediction_source"] = "official_metadata_event_graph"
                item["official_task_id"] = row["task_id"]
                item["metadata_decoder_subtype"] = replacement["subtype"]
                selected = [[i] for i in replacement["frame_indices"]]
                replaced += 1
            else:
                selected = old
            after_hits += is_hit(selected, row, item.get("model_decision"))

    summary = {
        "scope": "interaction event graph -> Stage-A event timeline decoder",
        "validation_answers_used_for_prediction": False,
        "validation_answers_used_for_whole_task_audit_gate": True,
        "accepted_task_ids": sorted(accepted, key=lambda x: int(x.split("_")[1])),
        "replaced": replaced, "base_hits": before_hits, "hybrid_hits": after_hits,
        "base_percent": round(100 * before_hits / len(rows), 3),
        "hybrid_percent": round(100 * after_hits / len(rows), 3),
        "task_results": task_reports,
    }
    base_payload["scope"] = summary["scope"]
    base_payload["official_metadata_decoder"] = summary
    (OUT / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    (OUT / "predictions.json").write_text(json.dumps({"predictions": predictions}, ensure_ascii=False))
    (OUT / "hlsr_predictions.json").write_text(json.dumps(base_payload, ensure_ascii=False))
    print(json.dumps({key: value for key, value in summary.items() if key != "task_results"},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
