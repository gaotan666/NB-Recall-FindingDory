"""Select frames using the question text and visually extracted transfers."""

import argparse
import collections
import json
import re
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
QUESTIONS = ROOT / "data/findingdory-subsampled-96/data/validation-00000-of-00001.parquet"
ORDINALS = {word: index for index, word in enumerate(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh".split())}
ALIASES = {
    "shelf": "shelves", "shelving": "shelves", "sofa": "couch", "dresser": "chest of drawers",
    "washing machine": "washer dryer", "washer": "washer dryer", "dryer": "washer dryer",
    "gray": "grey", "round": "circular", "sphere": "spherical", "wooden": "wood",
    "ceramics": "ceramic", "toy figure": "android figure", "cell phone": "cellphone",
    "mobile phone": "cellphone", "phone": "cellphone", "smartphone": "cellphone",
    "kettle": "teapot", "tape roll": "tape", "roll of tape": "tape",
}


def normal(text):
    value = re.sub(r"[^a-z0-9]+", " ", (text or "").lower()).strip()
    value = re.sub(r"^(?:a|an|the) ", "", value)
    return ALIASES.get(value, value)


def matches(observed, asked):
    observed, asked = normal(observed), normal(asked)
    if not observed or not asked:
        return False
    return observed == asked or (
        len(asked) >= 4 and re.search(r"\b" + re.escape(asked) + r"\b", observed) is not None)


def field(event, name):
    return event.get("fields", {}).get(name)


def object_index(events, description):
    description = normal(description)
    first, _, rest = description.partition(" ")
    if first in ORDINALS:
        index, description = ORDINALS[first], rest
    else:
        index = None
    found = [i for i, event in enumerate(events)
             if matches(field(event, "object_category"), description)]
    if index is None:
        return found[0] if len(found) == 1 else None
    return found[index] if index < len(found) else None


def item(events, index, phase):
    if index is None or not 0 <= index < len(events):
        return None
    run = events[index][phase]
    return [run["frame"]] if run else None


def unique_receptacle(events, category, field_name):
    matches_found = [index for index, event in enumerate(events)
                     if matches(field(event, field_name), category)]
    return matches_found[0] if len(matches_found) == 1 else None


def revisitation(events, question):
    match = re.fullmatch(r"revisit all the (.+) you (picked objects from|placed objects on|interacted with) yesterday", question)
    if not match:
        return None
    target, clause = match.groups()
    if target in {"object", "objects"}:
        return None
    phases = {"picked objects from": ["pick"], "placed objects on": ["place"],
              "interacted with": ["pick", "place"]}[clause]
    nodes = []
    for phase in phases:
        for event in events:
            key = "start_receptacle" if phase == "pick" else "goal_receptacle"
            value = field(event, key)
            run = event[phase]
            if target not in {"receptacle", "receptacles"} and not matches(value, target):
                continue
            if not value or not run:
                return None
            nodes.append((normal(value), run["frame"]))
    # A repeated category does not establish whether it is the same furniture.
    if len(nodes) != len({label for label, _ in nodes}):
        return None
    return [frame for _, frame in nodes] or None


def relative(events, question):
    phase = "pick" if "receptacle that you picked" in question else "place"
    match = re.search(r"between the interactions with (.+?) and (.+)$", question)
    if match:
        first, last = [object_index(events, desc) for desc in match.groups()]
        if first is not None and last is not None and abs(first - last) == 2:
            return item(events, (first + last) // 2, phase)
        return None
    match = re.search(
        r"(immediately|right|\d+ interactions?) (before|after) "
        r"(?:ending the interaction with|starting the interaction with|you started interacting with|"
        r"you finished interacting with) (.+)$", question)
    if not match:
        return None
    distance, direction, anchor = match.groups()
    index = object_index(events, anchor)
    offset = int(distance.split()[0]) if distance[0].isdigit() else 1
    return item(events, None if index is None else index + offset * (
        1 if direction == "after" else -1), phase)


def select(events, prompt):
    question = prompt.lower().removeprefix("the robot's goal is: ").strip().rstrip(".")
    if not events or "farthest" in question or "did not" in question or "specific order" in question:
        return None, "fallback"
    if question.startswith("revisit "):
        return revisitation(events, question), "revisitation"
    if " took the " in question and " time to rearrange" in question:
        durations = [(event["place"]["start"] - event["pick"]["end"], i)
                     for i, event in enumerate(events) if event["place"]]
        if durations:
            choose = max if "longest" in question else min
            return item(events, choose(durations)[1], "place"), "duration"
        return None, "fallback"
    if any(term in question for term in (" interaction with ", " interacting with ", "between the interactions")):
        return relative(events, question), "relative_order"
    match = re.fullmatch(r"navigate to the room where you (picked|placed) the (.+?) (?:from|in)", question)
    if match:
        action, target = match.groups()
        ordinal = target.removesuffix(" object")
        index = ORDINALS.get(ordinal)
        if index is None:
            index = object_index(events, target)
        return item(events, index, "pick" if action == "picked" else "place"), "room_of_interaction"
    match = re.fullmatch(r"navigate to the receptacle that you picked the (.+?) from", question)
    if match:
        return item(events, object_index(events, match[1]), "pick"), "source_of_object"
    match = re.fullmatch(r"navigate to the object that you picked from the (.+)", question)
    if match:
        return item(events, unique_receptacle(events, match[1], "start_receptacle"),
                    "place"), "object_from_source"
    match = re.fullmatch(r"navigate to (?:a|an|any) (.+) you (picked an object from|placed an object on)", question)
    if match:
        target, clause = match.groups()
        phase = "pick" if clause.startswith("picked") else "place"
        slot = "start_receptacle" if phase == "pick" else "goal_receptacle"
        index = 0 if target == "receptacle" else unique_receptacle(events, target, slot)
        return item(events, index, phase), "named_receptacle"
    attribute_patterns = {
        "shape": r"navigate to (?:a|an) (.+?) shaped object that you interacted with yesterday",
        "color": r"navigate to (?:a|an) (.+?) colored object(?: again)? that you interacted with yesterday",
        "print_or_design": r"navigate to an interacted object with (.+?) on it",
        "material": r"navigate to an already interacted object that is made of (.+)",
        "functionality": r"navigate to an object that is used for (.+?) that you interacted with yesterday",
    }
    for name, pattern in attribute_patterns.items():
        match = re.fullmatch(pattern, question)
        if match:
            valid = [i for i, event in enumerate(events) if matches(field(event, name), match[1])]
            return item(events, valid[0] if valid else None, "place"), f"attribute_{name}"
    if question == "navigate to any object that you interacted with yesterday":
        return item(events, 0, "place"), "any_object"
    match = re.fullmatch(r"navigate to the (.+?) that you interacted with yesterday", question)
    if match and not match[1].endswith(" object"):
        return item(events, object_index(events, match[1]), "place"), "named_object"
    return None, "fallback"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("episodes", nargs="+", type=int)
    args = parser.parse_args()
    episodes = {f"ep_{i}": json.loads((ROOT / "reports/graphs" / f"ep_{i}.json").read_text())["events"]
                for i in args.episodes}
    counters = collections.Counter()
    answers = {}
    for row in pq.read_table(QUESTIONS, columns=["ep_id", "question"]).to_pylist():
        episode = row["ep_id"]
        if episode not in episodes:
            continue
        question_id = f"{episode}:{counters[episode]}"
        counters[episode] += 1
        prediction, rule = select(episodes[episode], row["question"])
        if prediction is not None and (len(set(prediction)) != len(prediction) or
                                       any(not 0 <= i < 96 for i in prediction)):
            raise ValueError(f"Invalid frame indices for {question_id}: {prediction}")
        answers[question_id] = {"question": row["question"], "frames": prediction, "rule": rule}
    assert counters.keys() == episodes.keys()
    result = ROOT / "reports" / "visual_answers.json"
    result.write_text(json.dumps(answers, ensure_ascii=False, indent=2))
    print(f"{sum(bool(row['frames']) for row in answers.values())}/{len(answers)} "
          "questions answered from the visual event graph")


if __name__ == "__main__":
    main()
