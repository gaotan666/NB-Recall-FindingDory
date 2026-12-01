"""Re-observe unresolved single-target event-graph requests from the video."""

import argparse
import collections
import json
import re
from pathlib import Path

import torch

from generate import Reader, parse, read_video
from ground_handheld import chip
from localize_transferred_object import HeldObjectLocator, predict_boxes
from read_with_trained_model import VIDEO
from submission3_video_metadata import (
    ATTRIBUTE_FIELDS,
    ATTRIBUTE_PATTERNS,
    NAME_PATTERNS,
    atomic_json,
    graph_from_record,
    question_index,
)

PROMPT = """The video shows a robot moving objects. Each numbered transfer
has pickup then placement photos. For each request, find the transfer that
matches the named object, surface or visible attribute. Use optical
evidence from the supplied photos. The requested object is the one moved
by the gripper. A pickup surface is what held it before pickup, and a
placement surface is what held it at the end. Do not infer matches just
from nearby objects or guess a transfer when no clear match is visible.
Return JSON only: {"matches":[0,2,0]}. The list follows the request order.
Each value is the transfer number, or 0 if unsupported or ambiguous.
Do not return frame numbers. /no_think"""
RELATIVE = re.compile(
    r"(right|immediately|\d+ interactions?) (before|after) "
    r"(?:you started interacting with|you finished interacting with|"
    r"starting the interaction with|ending the interaction with) (.+)$"
)
BETWEEN = re.compile(r"between the interactions with (.+?) and (.+)$")


def task_query(number, question):
    text = question.lower().removeprefix("the robot's goal is: ").strip().rstrip(".")
    if 16 <= number <= 20:
        match = re.fullmatch(ATTRIBUTE_PATTERNS[number-16], text)
        if match:
            return [(ATTRIBUTE_FIELDS[number-16], match[1], 0)], "place", "attribute"
    elif 36 <= number <= 46:
        phase = "pick" if number in {42, 44, 46} else "place"
        if match := BETWEEN.search(text):
            return [("object", match[1], 1), ("object", match[2], -1)], phase, "order"
        if match := RELATIVE.search(text):
            amount, direction, label = match.groups()
            offset = int(amount.split()[0]) if amount[0].isdigit() else 1
            return [("object", label, offset if direction == "after" else -offset)], phase, "order"
    elif number in (9, 12, 13, 14, 15, 28, 29):
        match = re.fullmatch(NAME_PATTERNS[number], text)
        if match:
            field = "pickup surface" if number in (12, 15) else "placement surface" if number == 13 else "object"
            phase = "pick" if number in (12, 14, 28) else "place"
            return [(field, match[1], 0)], phase, "name"
    return None


def eligible(predictions):
    questions = question_index()
    by_episode = collections.defaultdict(dict)
    for qid, row in predictions.items():
        if row["original_branch"] != "event_graph_decoder" or row["source"] != "fallback":
            continue
        parsed = task_query(int(questions[qid]["task_id"].split("_")[1]), row["question"])
        if parsed:
            by_episode[int(questions[qid]["ep_id"][3:])][qid] = parsed
    return by_episode


def describe_views(record, frames, locator):
    samples = []
    for index, event in enumerate(record["events"], start=1):
        for phase in ("pick", "place"):
            anchor = event.get(f"{phase}_anchor")
            if anchor is not None:
                after = max(0, min(95, anchor + (1 if phase == "place" else 0)))
                samples.append((index, phase, anchor, after))
    boxes = predict_boxes(locator, [frames[anchor] for _, _, anchor, _ in samples]) if samples else []
    originals, closeups = [], []
    evidence = dict(frames)
    for (index, phase, anchor, after), proposals in zip(samples, boxes, strict=True):
        title = f"Transfer {index} {phase}"
        originals.append((title, [anchor]))
        synthetic = len(evidence)
        evidence[synthetic] = chip(frames[anchor], proposals[0])
        closeups.append((title + " close and context", [synthetic, after]))
    return [originals, closeups], evidence


def parse_matches(raw, count, maximum):
    items = parse(raw).get("matches", [])
    if not isinstance(items, list) or len(items) != count:
        return [0] * count
    return [item if type(item) is int and 0 < item <= maximum else 0 for item in items]


def apply(items, prediction_file, output):
    previous = json.loads(prediction_file.read_text())
    questions = eligible(previous)
    applied = 0
    for data_file in sorted(items.glob("ep_*.json")):
        report = json.loads(data_file.read_text())
        for qid, proposal in report["proposals"].items():
            if qid not in questions[report["episode"]] or proposal["question"] != previous[qid]["question"]:
                raise ValueError(f"Ineligible proposed update on {qid}")
            if proposal["frames"] != previous[qid]["frames"]:
                previous[qid].update(proposal)
                applied += 1
    atomic_json(output, previous)
    print(f"Applied {applied} visually supported differences out of {len(previous)} questions", flush=True)


def infer(args):
    predictions = json.loads(args.predictions.read_text())
    questions = eligible(predictions)
    data = json.loads(args.records.read_text())["episodes"]
    by_episode = {episode["episode_id"]: episode for episode in data}
    locator = HeldObjectLocator().cuda().eval()
    locator.load_state_dict(torch.load(args.locator, map_location="cuda", weights_only=True))
    reader = Reader()
    for number in args.episodes:
        output = args.out / f"ep_{number}.json"
        if output.exists():
            continue
        record = by_episode[number]
        items = questions[number]
        if not items or not record["events"]:
            atomic_json(output, {"episode": number, "tested": len(items), "observed": [], "proposals": {}})
            continue
        graph = graph_from_record(record, use_evidence=True)
        _, frames = read_video(VIDEO / f"ep_{number}.mp4", 96)
        visual, evidence = describe_views(record, frames, locator)
        requests = list(dict.fromkeys((field, value) for entries, _, _ in items.values()
                                      for field, value, _ in entries))
        supported, observed = {}, []
        for start in range(0, len(requests), 14):
            block = requests[start:start+14]
            task = ("Requested visual matches in this order\n" +
                    "\n".join(f"{field} = {value}" for field, value in block))
            jobs = [sections + [(task, [])] for sections in visual]
            raw = reader.read_batch(jobs, evidence, PROMPT, size=320, max_tokens=144)
            first, second = [parse_matches(answer, len(block), len(graph.objects)) for answer in raw]
            for request, a, b in zip(block, first, second, strict=True):
                if a and a == b:
                    supported[request] = a - 1
                observed.append({"field": request[0], "value": request[1], "matches": [a, b]})
        proposals = {}
        for qid, (entries, phase, family) in items.items():
            expected = {supported[field, value] + offset for field, value, offset in entries
                        if (field, value) in supported}
            if len(expected) != 1:
                continue
            index, = expected
            frame = graph.frame(index, phase)
            if frame is not None:
                proposals[qid] = {"frames": [frame], "source": "generated_record", "decision": "ANSWER",
                                  "rule": f"visual_review_{family}", "question": predictions[qid]["question"]}
        atomic_json(output, {"episode": number, "tested": len(items), "observed": observed,
                             "proposals": proposals})
        print(f"ep_{number}: {len(proposals)} accepted / {len(items)} eligible", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    generation = commands.add_parser("infer")
    generation.add_argument("--records", type=Path, required=True)
    generation.add_argument("--predictions", type=Path, required=True)
    generation.add_argument("--locator", type=Path, required=True)
    generation.add_argument("--out", type=Path, required=True)
    generation.add_argument("--episodes", nargs="+", type=int, required=True)
    folding = commands.add_parser("apply")
    folding.add_argument("--items", type=Path, required=True)
    folding.add_argument("--predictions", type=Path, required=True)
    folding.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "infer":
        infer(args)
    else:
        apply(args.items, args.predictions, args.out)


if __name__ == "__main__":
    main()
