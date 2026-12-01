"""Use generated episode metadata in the original Submission 3 event graph."""

import argparse
import collections
import copy
import json
from pathlib import Path
import re
import sys

import pyarrow.parquet as pq

from audit import validate

ARCHIVE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ARCHIVE), str(ARCHIVE / "scripts")]
from build_event_graph_decoder import EpisodeGraph, decode, interaction_runs, norm_asset

PARQUET = ARCHIVE / "data/findingdory-subsampled-96/data/validation-00000-of-00001.parquet"
FROZEN = ARCHIVE / "reports/event_graph_decoder/hlsr_predictions.json"
FALLBACK = ARCHIVE / "reports/event_clock_hybrid/hlsr_event_clock_predictions.json"
ORDINALS = "first second third fourth fifth sixth seventh eighth ninth tenth eleventh".split()
ATTRIBUTE_FIELDS = ("shape", "color", "print_or_design", "material", "functionality")
NAME_PATTERNS = {
    9: r"navigate to (?:the|a|an) (.+?) that you interacted with yesterday",
    12: r"navigate to (?:a|an|the) (.+?) you picked an object from",
    13: r"navigate to (?:a|an|the) (.+?) you placed an object on",
    14: r"navigate to the receptacle that you picked the (.+?) from",
    15: r"navigate to the object that you picked from the (.+)",
    28: r"navigate to the room where you picked the (.+?) from",
    29: r"navigate to the room where you placed the (.+?) in",
    54: r"revisit all the (.+?) you placed objects on yesterday",
    55: r"revisit all the (.+?) you picked objects from yesterday",
}
PROPERTY_NAMES = {
    14: "initial_object", 15: "start_receptacle", 28: "obj_cat_initial", 29: "obj_cat_final",
}
ATTRIBUTE_PATTERNS = (
    r"navigate to (?:a|an) (.+?) shaped object that you interacted with yesterday",
    r"navigate to (?:a|an) (.+?) colored object(?: again)? that you interacted with yesterday",
    r"navigate to an interacted object with (.+?) on it",
    r"navigate to an already interacted object that is made of (.+)",
    r"navigate to an object that is used for (.+?) that you interacted with yesterday",
)
ALIASES = {
    "sofa": "couch", "shelf": "shelves", "cabinets": "cabinet",
    "dresser": "chest_of_drawers", "washing_machine": "washer_dryer",
    "mobile_phone": "cellphone", "cell_phone": "cellphone", "phone": "cellphone",
    "coffee_table": "table", "side_table": "table", "dining_table": "table",
    "bedside_table": "stand", "nightstand": "stand",
    "eyeglasses": "spectacles", "glasses": "spectacles",
    "game_console": "gaming_console", "baseball_bat": "baseballbat",
    "mug": "cup", "coffee_mug": "cup", "toy_car": "toy_vehicle", "toy_train": "toy_vehicle",
    "gray": "grey", "circle": "circular", "rectangle": "rectangular", "round": "circular",
}


def canonical(value):
    text = re.sub(r"^(?:a|an|the)\s+", "", (value or "").strip().lower())
    value = re.sub(r"[^a-z0-9]+", "_", text).strip("_")
    return ALIASES.get(value, value)


def property_label(field, value):
    normalized = canonical(value)
    if field in {"color", "material"} and "_and_" in normalized:
        return "_and_".join(sorted(canonical(part) for part in normalized.split("_and_")))
    return normalized


def align_original_runs(graph, events, memory_key):
    # The source record can supply timestamps. Keep the frame from the existing Stage A run.
    runs = interaction_runs(memory_key)
    picks, places = [], []
    used = set()
    for event in events:
        for phase, result in (("pick", picks), ("place", places)):
            anchor = event.get(f"{phase}_anchor")
            candidates = [(abs(anchor-run["frame"]), index, run) for index, run in enumerate(runs)
                          if anchor is not None and index not in used and
                          run["start"]-1 <= anchor <= run["end"]+1]
            if not candidates:
                result.append(None)
                continue
            _, index, run = min(candidates, key=lambda option: option[:2])
            used.add(index)
            result.append(run)
    graph.picks, graph.places = picks, places


def graph_from_record(record, use_evidence=False):
    validate(record)
    record = copy.deepcopy(record)
    for field, entities, role in (
        ("target_receptacles", "candidate_start_receps", "start_receptacle"),
        ("goal_receptacles", "candidate_goal_receps", "goal_receptacle"),
    ):
        for event, ref, entity in zip(record["events"], record[field], record[entities], strict=True):
            identity = event.get("estimated_entities", {}).get(role)
            if identity:
                ref[0] = identity
                entity["object_name"] = identity
    for field in ("candidate_objects", "candidate_start_receps", "candidate_goal_receps"):
        for entity in record[field]:
            entity["object_category"] = canonical(entity["object_category"])
    attributes = {norm_asset(target): {field: property_label(field, event.get(field)) for field in ATTRIBUTE_FIELDS}
                  for target, event in zip(record["targets"], record["events"], strict=True)}
    record["instructions"] = {}
    memory_key = f"validation/ep_{record['episode_id']}"
    graph = EpisodeGraph(record, memory_key, attributes)
    if use_evidence:
        align_original_runs(graph, record["events"], memory_key)
    return graph


def candidate_indices(graph, name, role):
    result = []
    for index, event in enumerate(graph.meta["events"]):
        candidates = event.get("visual_candidates", {}).get(role, [])
        probability = max((float(p) for label, p in candidates if canonical(label) == name), default=0.)
        visual_reads = [event.get(f"vlm_{role}"), event.get("trained_reader", {}).get(role)]
        if role == "object_category":
            visual_reads.append(event.get("unprompted_object_category"))
        agreement = sum(canonical(label) == name for label in visual_reads)
        if agreement >= 2:
            probability = max(probability, .72)
        elif agreement:
            probability = max(probability, .36)
        if probability >= .35:
            result.append((probability, index))
    return sorted(result, key=lambda entry: (-entry[0], entry[1]))


def interaction_index(graph, label, use_candidates=False):
    label = label.strip()
    prefix, _, remainder = label.partition(" ")
    order = ORDINALS.index(prefix) if prefix in ORDINALS else 0
    name = canonical(remainder if prefix in ORDINALS else label)
    possibilities = [i for i, obj in enumerate(graph.objects) if obj["object_category"] == name]
    if order < len(possibilities):
        return possibilities[order]
    if use_candidates and order == 0:
        alternatives = candidate_indices(graph, name, "object_category")
        if alternatives and (len(alternatives) == 1 or alternatives[0][0]-alternatives[1][0] >= .15):
            return alternatives[0][1]
    return None


def between_indices(graph, left, right):
    def evidence(label):
        first = label.strip().partition(" ")[0]
        if first in ORDINALS:
            index = interaction_index(graph, label)
            return {index: 1.} if index is not None else {}
        name = canonical(label)
        scores = {index: strength for strength, index in candidate_indices(graph, name, "object_category")
                  if strength >= .45}
        scores.update({index: 1. for index, obj in enumerate(graph.objects)
                       if obj["object_category"] == name})
        return scores

    a, b = evidence(left), evidence(right)
    candidates = sorted(((min(a[i], b[i+2]), a[i]+b[i+2], i) for i in a if i+2 in b), reverse=True)
    if not candidates or (len(candidates) > 1 and candidates[0][0]-candidates[1][0] < .15):
        return None, None
    index = candidates[0][2]
    return index, index+2


def relative_ordinal(graph, question, use_candidates=False, joint_between=False):
    between = re.search(r"between the interactions with (.+?) and (.+)$", question)
    if between:
        start, end = (interaction_index(graph, label, use_candidates) for label in between.groups())
        if joint_between and (start is None or end is None or end - start != 2):
            jointly_aligned = between_indices(graph, *between.groups())
            if jointly_aligned[0] is not None:
                start, end = jointly_aligned
        if start is not None and end is not None and end - start == 2:
            middle = start + 1
        elif use_candidates and start is not None and end is None:
            middle = start + 1
        elif use_candidates and start is None and end is not None:
            middle = end - 1
        else:
            return None
        # Every training example of this template names consecutive anchors with one transfer between.
        return ORDINALS[middle] if 0 <= middle < min(len(ORDINALS), len(graph.objects)) else None
    match = re.search(
        r"(right|immediately|\d+ interactions?) (before|after) "
        r"(?:you started interacting with|you finished interacting with|"
        r"starting the interaction with|ending the interaction with) (.+)$",
        question)
    if not match:
        return None
    amount, direction, label = match.groups()
    index = interaction_index(graph, label, use_candidates)
    if index is None:
        return None
    offset = int(amount.split()[0]) if amount[0].isdigit() else 1
    target = index + (offset if direction == "after" else -offset)
    if 0 <= target < min(len(graph.objects), len(ORDINALS)):
        return ORDINALS[target]
    return None


def generated_instruction(task, question, graph, use_candidates=False, joint_between=False):
    question = question.lower().removeprefix("the robot's goal is: ").strip().rstrip(".")
    category, fields = None, []
    if task in NAME_PATTERNS:
        match = re.fullmatch(NAME_PATTERNS[task], question)
        if not match:
            return None
        value = canonical(match[1])
        if task in PROPERTY_NAMES:
            fields.append({"name": PROPERTY_NAMES[task], "value": value})
        else:
            category = value
    elif 16 <= task <= 20:
        match = re.fullmatch(ATTRIBUTE_PATTERNS[task-16], question)
        if not match:
            return None
        field = ATTRIBUTE_FIELDS[task-16]
        fields.append({"name": field, "value": property_label(field, match[1])})
    elif task in (26, 27, 31, 32, 33, 34, 35):
        ordinal = next((word for word in re.findall(r"\b[a-z]+\b", question) if word in ORDINALS), None)
        if not ordinal:
            return None
        fields.append({"name": "interaction_order", "value": ordinal})
    elif 36 <= task <= 46:
        ordinal = relative_ordinal(graph, question, use_candidates, joint_between)
        if not ordinal:
            return None
        fields.append({"name": "interaction_order", "value": ordinal})
    return {"goal_expr": {"inputs": [{"name": "X", "expr_type": category, "properties": fields}]}}


def decode_with_generated_labels(graph, task_id, task, instruction, use_candidates):
    graph.instructions[task_id] = instruction
    result, subtype = decode(graph, task_id)
    if result or not use_candidates:
        return result, subtype
    expression, = instruction["goal_expr"]["inputs"]
    if 16 <= task <= 20:
        field = ATTRIBUTE_FIELDS[task-16]
        value = expression["properties"][0]["value"]
        eligible = [(float(score), index) for index, event in enumerate(graph.meta["events"])
                    for label, score in event.get("attribute_hypotheses", {}).get(field, [])
                    if value == property_label(field, label) and score >= .40]
        eligible.sort(reverse=True)
        if not eligible or (len(eligible) > 1 and eligible[0][0]-eligible[1][0] < .14):
            return result, subtype
        item = graph.attributes[eligible[0][1]]
        old = item[field]
        try:
            item[field] = value
            return decode(graph, task_id)
        finally:
            item[field] = old
    if task not in NAME_PATTERNS:
        return result, subtype
    name = expression["expr_type"] or expression["properties"][0]["value"]
    if task in (12, 15, 55):
        entities, role = graph.starts, "start_receptacle"
    elif task in (13, 54):
        entities, role = graph.goals, "goal_receptacle"
    else:
        entities, role = graph.objects, "object_category"
    if any(entity["object_category"] == name for entity in entities):
        return result, subtype
    alternatives = candidate_indices(graph, name, role)
    if not alternatives or (len(alternatives) > 1 and alternatives[0][0]-alternatives[1][0] < .15):
        return result, subtype
    entity = entities[alternatives[0][1]]
    old = entity["object_category"]
    try:
        entity["object_category"] = name
        return decode(graph, task_id)
    finally:
        entity["object_category"] = old


def can_decode_spatial(task, graph):
    if task not in (21, 23, 24, 25):
        return True
    surfaces = graph.starts + graph.goals if task == 21 else graph.starts if task == 23 else graph.goals
    return bool(graph.robot and any(surface.get("position") for surface in surfaces))


def question_index():
    wanted = ["ep_id", "question", "task_id"]
    counts = collections.Counter()
    indexed = {}
    for row in pq.read_table(PARQUET, columns=wanted).to_pylist():
        episode = row["ep_id"]
        indexed[f"{episode}:{counts[episode]}"] = row
        counts[episode] += 1
    return indexed


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def run(records, output, episodes=None, use_evidence=False, use_candidates=False, joint_between=False):
    frozen = json.loads(FROZEN.read_text())["episodes"]
    fallback = json.loads(FALLBACK.read_text())["episodes"]
    wanted = {f"ep_{number}" for number in episodes} if episodes else set(frozen)
    if not episodes and (len(wanted) != 100 or sum(map(len, frozen.values())) != 5866):
        raise ValueError("Submission 3 must contain 100 episodes and 5,866 questions")
    data = {f"ep_{entry['episode_id']}": entry for entry in json.loads(records.read_text())["episodes"]}
    if not wanted <= data.keys():
        raise ValueError(f"Missing generated metadata for {sorted(wanted - data.keys())}")
    questions = question_index()
    outputs = {}
    counts = collections.Counter()
    for episode, tasks in frozen.items():
        if episode not in wanted:
            continue
        graph = graph_from_record(data[episode], use_evidence)
        for task_id, previous in tasks.items():
            qid = previous["question_id"]
            question = questions[qid]
            if question["task_id"] != task_id or question["ep_id"] != episode:
                raise ValueError(f"Archived question mismatch for {qid}")
            previous_branch = previous.get("prediction_source", "base_controller")
            is_event_branch = previous_branch == "event_graph_decoder"
            prediction = fallback[episode][task_id] if is_event_branch else previous
            decision = prediction.get("model_decision")
            frames = prediction["frame_indices"]
            rule = previous_branch if not is_event_branch else "original_fallback"
            if is_event_branch:
                task = int(task_id.split("_")[1])
                instruction = generated_instruction(task, question["question"], graph, use_candidates, joint_between)
                if instruction and graph.objects and can_decode_spatial(task, graph):
                    resolved, subtype = decode_with_generated_labels(graph, task_id, task, instruction, use_candidates)
                    if resolved:
                        frames = [group[0] for group in resolved]
                        decision = "ANSWER"
                        rule = subtype
            actual_source = "generated_record" if is_event_branch and rule != "original_fallback" else "fallback"
            counts["frozen_event_graph" if is_event_branch else "frozen_other_branch"] += 1
            counts["generated_record" if actual_source == "generated_record" else "frozen_or_fallback"] += 1
            if decision != "ANSWER":
                frames = [-1]
            if any(type(frame) is not int or not -1 <= frame < 96 for frame in frames):
                raise ValueError(f"Invalid generated frame for {qid}")
            outputs[qid] = {"frames": frames, "source": actual_source, "rule": rule,
                            "original_branch": previous_branch, "decision": decision,
                            "question": question["question"]}
    if len(outputs) != sum(len(frozen[episode]) for episode in wanted):
        raise ValueError("Missing or duplicate question predictions")
    if not episodes and (counts["frozen_event_graph"], counts["frozen_other_branch"]) != (3670, 2196):
        raise ValueError("The preserved route differs from the archived Submission 3 split")
    atomic_json(output, outputs)
    atomic_json(output.with_name("routing.json"), dict(counts))
    print(f"Generated {len(outputs)} predictions. {dict(counts)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", type=int)
    parser.add_argument("--align-video-evidence", action="store_true")
    parser.add_argument("--use-generated-candidates", action="store_true")
    parser.add_argument("--joint-between", action="store_true")
    args = parser.parse_args()
    run(args.records, args.out, args.episodes, args.align_video_evidence, args.use_generated_candidates,
        args.joint_between)


if __name__ == "__main__":
    main()
