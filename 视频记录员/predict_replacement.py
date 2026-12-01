"""Predict frames using the generated episode records and a video-derived fallback."""

import argparse
import collections
import json
import math
import re
import sys
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
sys.path.insert(0, str(PROJECT / "自建事件图_官方口径小测/scripts"))
from answer_from_video_events import ALIASES, ORDINALS, item, matches, normal, select

DATA = PROJECT / "data/findingdory-subsampled-96/data/validation-00000-of-00001.parquet"
BASE = PROJECT / "reports/event_clock_hybrid/hlsr_event_clock_predictions.json"
DEFAULT_EPISODES = [4, 16, 28, 40, 52, 64, 76, 88]


def as_event(record):
    result = dict(record)
    for phase in ("pick", "place"):
        frame = record.get(f"{phase}_anchor")
        if frame is None:
            frame = record.get(f"{phase}_frame")
        evidence = record["evidence_frames"][phase]
        result[phase] = {"frame": frame, "start": min(evidence), "end": max(evidence)} if (
            frame is not None and evidence) else None
    result["fields"] = record
    return result


def repeat_visit(events, question, use_requested_order=False):
    match = re.fullmatch(
        r"revisit all the (.+?) you (picked objects from|placed objects on|interacted with) yesterday"
        r"(?: in specific order\. the order to revisit them is: (.+))?", question)
    if not match:
        return None
    target, relation, order = match.groups()
    if target in {"object", "objects"}:
        slots = [("object_category", "place")]
    elif relation == "picked objects from":
        slots = [("start_receptacle", "pick")]
    elif relation == "placed objects on":
        slots = [("goal_receptacle", "place")]
    else:
        slots = [("start_receptacle", "pick"), ("goal_receptacle", "place")]
    destinations = []
    for role, phase in slots:
        for event in events:
            if event[phase] is None:
                return None
            label = event.get(role)
            if target not in {"object", "objects", "receptacle", "receptacles"}:
                if not label or not matches(label, target):
                    continue
            identity = event.get("estimated_entities", {}).get(role)
            point = event.get("estimated_positions", {}).get(role)
            destinations.append((label, identity, event[phase]["frame"], point))
    if not destinations:
        return None
    seen_names = set()
    seen_instances = set()
    frames = []
    kept = []
    indices = [ORDINALS[token] for token in re.findall(r"\b[a-z]+\b", order or "") if token in ORDINALS]
    for label, identity, frame, point in destinations:
        if identity and identity in seen_instances:
            continue
        if label in seen_names and not identity and len(slots) > 1:
            return None
        seen_names.add(label)
        if identity:
            seen_instances.add(identity)
        frames.append(frame)
        kept.append((label, frame, point))
    if order:
        # The request gives the number of unique places when it lists their whole order.
        if use_requested_order and sorted(indices) == list(range(len(indices))) and len(kept) > len(indices):
            while len(kept) > len(indices):
                duplicates = []
                for j, (label, _, point) in enumerate(kept):
                    for earlier_label, _, earlier_point in kept[:j]:
                        if label and earlier_label and normal(label) == normal(earlier_label):
                            distance = math.dist(point, earlier_point) if point and earlier_point else 1.5
                            duplicates.append((distance, j))
                if not duplicates:
                    return None
                _, duplicate = min(duplicates)
                kept.pop(duplicate)
            frames = [frame for _, frame, _ in kept]
        if not indices or max(indices) >= len(frames):
            return None
        frames = [frames[index] for index in indices]
    return frames if len(set(frames)) == len(frames) else None


def extended_select(events, prompt, use_requested_order=False):
    question = prompt.lower().removeprefix("the robot's goal is: ").strip().rstrip(".")
    if question.startswith("revisit "):
        predicted = repeat_visit(events, question, use_requested_order)
        if predicted:
            return predicted, "graph_revisit"
    if not events:
        return None, "fallback"
    ordinal = "|".join(ORDINALS)
    match = re.fullmatch(rf"navigate to the ({ordinal}) (object|receptacle) (?:that )?you (.*)", question)
    if match:
        position, kind, verb = match.groups()
        if ((kind == "object" and verb == "interacted with yesterday") or
                (kind == "receptacle" and verb in {"picked an object from", "placed an object on"})):
            phase = "pick" if verb.startswith("picked") else "place"
            return item(events, ORDINALS[position], phase), "graph_ordinal"
    return select(events, prompt)


def mentioned_in_question(question, name):
    name = normal(name)
    if not name:
        return False
    aliases = [term for term, value in ALIASES.items() if value == name]
    return any(re.search(r"\b" + re.escape(term) + r"\b", question) is not None
               for term in [name, *aliases])


def alternate_lookup(events, prompt, binding_evidence=False):
    query = normal(prompt)
    proposals = {}
    for index, event in enumerate(events):
        for role, candidates in event.get("visual_candidates", {}).items():
            for name, confidence in candidates:
                threshold = .32 if role == "object_category" else .45
                mentioned = mentioned_in_question(query, name) if binding_evidence else matches(query, name)
                if confidence < threshold or not mentioned or matches(event.get(role), name):
                    continue
                variant = list(events)
                variant[index] = {**event, role: name, "fields": {**event["fields"], role: name}}
                frames, rule = extended_select(variant, prompt)
                if frames:
                    key = tuple(frames)
                    proposals[key] = max(proposals.get(key, 0), confidence)
    ranked = sorted(proposals.items(), key=lambda item: item[1], reverse=True)
    if ranked and (len(ranked) == 1 or ranked[0][1] - ranked[1][1] >= .15):
        return list(ranked[0][0])
    return None


def farthest(events, question, robot, use_video_distance=False):
    if "farthest from your current location" not in question or "did not" in question:
        return None
    if "that you picked" in question:
        slots = [("start_receptacle", "pick")]
    elif "that you placed" in question:
        slots = [("goal_receptacle", "place")]
    elif question.startswith("navigate to the object"):
        slots = [("goal_receptacle", "place")]
    else:
        slots = [("start_receptacle", "pick"), ("goal_receptacle", "place")]
    choices = []
    for role, phase in slots:
        for event in events:
            position = event.get("estimated_positions", {}).get(role)
            expected = event.get("estimated_end_distance", {}).get(phase) if use_video_distance else None
            if expected is not None and event[phase]:
                choices.append((float(expected), event[phase]["frame"]))
            elif not use_video_distance and robot and position and event[phase]:
                distance = math.hypot(position[0] - robot[0], position[2] - robot[2])
                choices.append((distance, event[phase]["frame"]))
    if len(choices) < max(2, len(events) * len(slots) - 1):
        return None
    choices.sort(reverse=True)
    if choices[0][0] - choices[1][0] < (.3 if use_video_distance else 1):
        return None
    return [choices[0][1]]


def find_static(question, seen):
    match = re.fullmatch(r"navigate to (?:a|an) (.+)", question)
    if not match or len(match[1].split()) > 4:
        return None
    candidates = [row for name, rows in seen.items() if matches(name, match[1]) for row in rows]
    if not candidates:
        return None
    frame, depth = min(candidates, key=lambda row: (row[1], row[0]))
    return [frame] if depth <= 1.6 else None


def find_moved_object(question, events):
    request = re.fullmatch(r"navigate to (?:a|an) (.+)", question)
    if not request or len(request[1].split()) > 4:
        return None
    for event in reversed(events):
        name = event.get("object_category")
        if not event["place"] or not matches(name, request[1]):
            continue
        candidates = dict(event.get("visual_candidates", {}).get("object_category", []))
        landed = (name == event.get("unprompted_object_category") and name == event.get("vlm_object_category"))
        if landed or candidates.get(name, 0) >= .55:
            return [event["place"]["frame"]]
    return None


def match_visible_attribute(question, events):
    patterns = {
        "shape": r"navigate to (?:a|an) (.+?) shaped object that you interacted with yesterday",
        "color": r"navigate to (?:a|an) (.+?) colored object(?: again)? that you interacted with yesterday",
        "print_or_design": r"navigate to an interacted object with (.+?) on it",
        "material": r"navigate to an already interacted object that is made of (.+)",
        "functionality": r"navigate to an object that is used for (.+?) that you interacted with yesterday",
    }
    shape_aliases = {"circle": "circular", "sphere": "spherical", "rectangle": "rectangular",
                     "cylinder": "cylindrical", "cuboid": "rectangular", "cubical": "cube",
                     "triangle": "triangular", "ellipse": "oval"}
    for attr, pattern in patterns.items():
        ask = re.fullmatch(pattern, question)
        if not ask:
            continue
        asked = normal(ask[1])
        if attr == "shape":
            asked = shape_aliases.get(asked, asked)
        for event in events:
            if not event["place"]:
                continue
            observed = normal(event.get(attr))
            if attr == "shape":
                observed = shape_aliases.get(observed, observed)
            if asked and (observed == asked or mentioned_in_question(observed, asked)):
                return [event["place"]["frame"]]
    return None


def interaction_query(events, question, expanded_rules=False):
    if expanded_rules and question in ("navigate to any receptacle you interacted with",
                                       "navigate to any receptacle you interacted with yesterday"):
        for index in range(len(events)):
            for phase in ("pick", "place"):
                if frames := item(events, index, phase):
                    return frames
    match = re.fullmatch(
        r"navigate to the (object that you picked from|receptacle that you picked) "
        r"the (\w+) (receptacle|object)(?: from)?", question)
    if match and match[2] in ORDINALS:
        if (match[1], match[3]) in {
            ("object that you picked from", "receptacle"),
            ("receptacle that you picked", "object"),
        }:
            return item(events, ORDINALS[match[2]], "place" if match[1].startswith("object") else "pick")
    return None


def unhandled_visible_target(events, question, seen, objects, receptacles):
    match = re.fullmatch(r"navigate to (?:any|a|an) (.+?) (?:that )?you did not interact with(?: yesterday)?", question)
    if not match or not events:
        return None
    expected = match[1]
    if expected == "object":
        categories, roles = objects, ("object_category",)
    elif expected == "receptacle" or any(matches(label, expected) for label in receptacles):
        categories, roles = receptacles, ("start_receptacle", "goal_receptacle")
    else:
        categories, roles = objects, ("object_category",)
    moved = {event.get(role) for event in events for role in roles if event.get(role)}
    if not moved:
        return None
    candidates = [
        (depth, frame) for label, samples in seen.items()
        if label in categories and (expected in {"object", "receptacle"} or matches(label, expected))
        and not any(matches(old, label) or matches(label, old) for old in moved)
        for frame, depth in samples if depth <= 1.6
    ]
    return [min(candidates)[1]] if candidates else None


def reader_outputs(paths, wanted):
    rows = {}
    for path in paths:
        with path.open() as handle:
            for record in map(json.loads, handle):
                key = record["question_id"]
                if key.split(":")[0] not in wanted or not record.get("valid"):
                    continue
                groups = record.get("prediction", [])
                if groups and all(len(group) == 1 and type(group[0]) is int and
                                  0 <= group[0] < 96 for group in groups):
                    rows[key] = [group[0] for group in groups]
    return rows


def agreement_fallback(first, second, events, question):
    if not first or not second or len(first) != len(second):
        return None
    if max(abs(a-b) for a, b in zip(first, second, strict=True)) > 2:
        return None
    if len(first) > 1 or "farthest" in question or "did not" in question:
        return first if first == second else None
    for event in events:
        for phase in ("pick", "place"):
            span = event[phase]
            if span and span["start"] <= first[0] <= span["end"] and span["start"] <= second[0] <= span["end"]:
                return first
    return first if first == second else None


def preference_for_scene_context(question):
    return ("farthest from your current location" in question
            or question.startswith("navigate to the room where ")
            or "that you picked the " in question
            or "that you picked from the " in question
            or question.startswith(("navigate to a ", "navigate to an ")))


def load_graphs(path, wanted):
    if path.is_file():
        records = json.loads(path.read_text())["episodes"]
    else:
        records = [json.loads((path / f"{episode}.json").read_text())["episodes"][0] for episode in wanted]
    graphs = {f"ep_{record['episode_id']}": (record, [as_event(event) for event in record["events"]])
              for record in records if f"ep_{record['episode_id']}" in wanted}
    if graphs.keys() != wanted:
        raise ValueError("Generated records do not cover the requested episodes")
    return graphs


def predict(graph_directory, output, episode_ids, recheck_directory=None, expanded_rules=False,
            use_video_distance=False, use_requested_order=False, reader_fallback=False,
            binding_evidence=False, scene_graph_directory=None):
    wanted = {f"ep_{i}" for i in episode_ids}
    graphs = load_graphs(graph_directory, wanted)
    scene_graphs = {
        episode: (graph["scene_context"], [as_event(event) for event in graph["scene_context"]["events"]])
        for episode, (graph, _) in graphs.items() if "scene_context" in graph
    }
    if scene_graph_directory:
        scene_graphs = load_graphs(scene_graph_directory, wanted)
    if scene_graphs and scene_graphs.keys() != wanted:
        raise ValueError("The scene context does not cover the same episode set")
    base = json.loads(BASE.read_text())["episodes"]
    fallbacks = {row["question_id"]: row
                 for episode in wanted for row in base[episode].values()}
    rows = pq.read_table(DATA, columns=["ep_id", "question"]).to_pylist()
    counters = collections.Counter()
    predictions = {}
    if reader_fallback:
        trained_readers = (
            reader_outputs([PROJECT / "reports/answer_segment16_multitarget3200_offline/predictions.jsonl"], wanted),
            reader_outputs(sorted((PROJECT / "reports/answer_segment16_trainset5356_offline").glob(
                "shard*/predictions.jsonl")), wanted),
        )
    if expanded_rules:
        import joblib

        vocabularies = joblib.load(ROOT / "输出/离线小测/visual_calibration.joblib")["roles"]
        objects = set(vocabularies["object_category"]["vocabulary"])
        receptacles = set(vocabularies["start_receptacle"]["vocabulary"]) | set(
            vocabularies["goal_receptacle"]["vocabulary"])
    for row in rows:
        episode = row["ep_id"]
        if episode not in graphs:
            continue
        key = f"{episode}:{counters[episode]}"
        counters[episode] += 1
        question = row["question"].lower().removeprefix("the robot's goal is: ").strip().rstrip(".")
        if scene_graphs and preference_for_scene_context(question):
            graph, events = scene_graphs[episode]
        else:
            graph, events = graphs[episode]
        graph_frames = interaction_query(events, question, expanded_rules) if (
            expanded_rules or binding_evidence) else None
        if graph_frames:
            rule = "graph_transfer_relation"
        else:
            graph_frames, rule = extended_select(events, row["question"], use_requested_order)
        if not graph_frames and expanded_rules:
            graph_frames = unhandled_visible_target(events, question, graph.get("visually_seen_categories", {}),
                                                    objects, receptacles)
            if graph_frames:
                rule = "graph_visible_noninteraction"
        if not graph_frames:
            graph_frames = alternate_lookup(events, row["question"], binding_evidence)
            if graph_frames:
                rule = "graph_secondary_category"
        if not graph_frames:
            graph_frames = farthest(events, question, graph.get("nav_goal_pos"), use_video_distance)
            if graph_frames:
                rule = "graph_spatial"
        if not graph_frames and binding_evidence:
            graph_frames = match_visible_attribute(question, events)
            if graph_frames:
                rule = "graph_visual_attribute"
        if not graph_frames and binding_evidence:
            graph_frames = find_moved_object(question, events)
            if graph_frames:
                rule = "graph_moved_object_position"
        if not graph_frames:
            graph_frames = find_static(question, graph.get("visually_seen_categories", {}))
            if graph_frames:
                rule = "graph_static"
        if key not in fallbacks:
            continue
        base_row = fallbacks[key]
        frames = graph_frames or base_row["frame_indices"]
        if not graph_frames and reader_fallback and not base_row.get("prediction_source"):
            a, b = [reader.get(key) for reader in trained_readers]
            alternative = agreement_fallback(a, b, events, question)
            if alternative:
                frames, rule = alternative, "reader_agreement"
        if any(type(i) is not int or not -1 <= i < 96 for i in frames):
            raise ValueError(f"Frame outside the sampled video: {episode}, {frames}")
        predictions[key] = {"frames": frames, "source": "generated_record" if graph_frames else "fallback",
                            "rule": rule, "question": row["question"]}
    if predictions.keys() != fallbacks.keys():
        raise ValueError("Question IDs do not match the benchmark pilot")
    if recheck_directory:
        for episode in sorted(wanted):
            result = json.loads((recheck_directory / f"{episode}.json").read_text())
            for key, proposal in result["proposals"].items():
                base_row = predictions[key]
                if (key.startswith(episode + ":") and proposal["question"] == base_row["question"] and
                        base_row["source"] == "fallback"):
                    predictions[key] = proposal
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    temporary.write_text(json.dumps(predictions, indent=2, ensure_ascii=False))
    temporary.replace(output)
    print(f"{sum(p['source']=='generated_record' for p in predictions.values())}/{len(predictions)} "
          f"use the generated record. Saved {output}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--episodes", nargs="+", type=int, default=DEFAULT_EPISODES)
    parser.add_argument("--rechecks", type=Path)
    parser.add_argument("--expanded-rules", action="store_true")
    parser.add_argument("--video-distance", action="store_true")
    parser.add_argument("--use-requested-order", action="store_true")
    parser.add_argument("--reader-fallback", action="store_true")
    parser.add_argument("--binding-evidence", action="store_true")
    parser.add_argument("--scene-records", type=Path)
    args = parser.parse_args()
    predict(args.records, args.out, args.episodes, args.rechecks, args.expanded_rules, args.video_distance,
            args.use_requested_order, args.reader_fallback, args.binding_evidence, args.scene_records)


if __name__ == "__main__":
    main()
