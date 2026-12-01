"""Revisit visible transfer evidence for property and ordering queries."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

from PIL import Image, ImageDraw, ImageFont, ImageOps

from contact_crop_views import contact_views, load_locator
from generate import Reader, parse, read_video
from read_with_trained_model import VIDEO
from submission3_video_metadata import ATTRIBUTE_FIELDS, ATTRIBUTE_PATTERNS, atomic_json, graph_from_record, question_index

RELATIVE = re.compile(r"(right|immediately|\d+ interactions?) (before|after) "
                      r"(?:you started interacting with|you finished interacting with|"
                      r"starting the interaction with|ending the interaction with) (.+)$")
BETWEEN = re.compile(r"between the interactions with (.+?) and (.+)$")
PROMPT = """This image tabulates transfers in one robot video in chronological order. Each numbered
event has two close views of the object being moved, one during pickup and one during placement.
Select the numbered event that matches the request. Judge the small moved item, not the furniture,
robot arm or background. Return 0 if you cannot find a convincing match. Return JSON with the key
event and an integer value. /no_think"""


def event_views(frames, events, locator):
    pairs = [(i, event["pick_anchor"], event["place_anchor"]) for i, event in enumerate(events, 1)
             if event.get("pick_anchor") in frames and event.get("place_anchor") in frames]
    views = contact_views(locator, frames, [(pick, place) for _, pick, place in pairs]) if pairs else []
    return [(index, images) for (index, _, _), images in zip(pairs, views, strict=True)]


def montage(views, include_context):
    per_row, width, height, footer = 5, 132, 132, 23
    count = (len(views)+per_row-1)//per_row
    sheet = Image.new("RGB", (2*per_row*width, count*(height+footer)), "#222222")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=17)
    for slot, (index, images) in enumerate(views):
        pick, pick_crop, place, place_crop = images
        x, y = (slot%per_row)*2*width, (slot//per_row)*(height+footer)
        for j, picture in enumerate((pick if include_context else pick_crop, place_crop)):
            image = ImageOps.contain(picture, (width-4, height-4))
            sheet.paste(image, (x+j*width+(width-image.width)//2, y+(height-image.height)//2))
        draw.text((x+width, y+height+footer//2), f"Event {index}", anchor="mm", font=font, fill="white")
    return sheet


def plan(queries, mode):
    prompts, bindings = {}, {}
    for key, row in queries:
        task = int(row["task_id"].split("_")[1])
        question = row["question"].lower().removeprefix("the robot's goal is: ").strip().rstrip(".")
        if mode in {"attributes", "both"} and 16 <= task <= 20:
            match = re.fullmatch(ATTRIBUTE_PATTERNS[task-16], question)
            if match is None:
                continue
            field = ATTRIBUTE_FIELDS[task-16].replace("_", " ")
            prompts[key] = f"Find the event whose moved item matches the requested {field}: {match[1]}."
            bindings[key] = ([key], 0, "place")
        elif mode in {"relative", "both"} and 36 <= task <= 46:
            between = BETWEEN.search(question)
            relative = RELATIVE.search(question)
            if between:
                names, offset = between.groups(), 1
            elif relative:
                amount, direction, name = relative.groups()
                count = int(amount.split()[0]) if amount[0].isdigit() else 1
                names, offset = (name,), count if direction == "after" else -count
            else:
                continue
            for name in names:
                prompts[name] = f"Find the event in which the robot moved the following item: {name}."
            bindings[key] = (names, offset, "pick" if task in {42, 44, 46} else "place")
    return prompts, bindings


def choose(reader, views, prompts, context):
    sheet = montage(views, context)
    observed = {index for index, _ in views}
    pool = list(prompts)
    outputs = {}
    for start in range(0, len(pool), 6):
        batch = pool[start:start+6]
        jobs = [[("Transfer observations", [0]), (prompts[key] + " Output an event number.", [])]
                for key in batch]
        replies = reader.read_batch(jobs, {0: sheet}, PROMPT, size=1344, max_tokens=18,
                                   assistant_prefix='{"event":')
        for key, reply in zip(batch, replies, strict=True):
            found = parse(reply).get("event")
            if type(found) is int and found in observed:
                outputs[key] = found
    return outputs


def proposals(graph, bindings, answers):
    output = {}
    for key, (names, offset, phase) in bindings.items():
        if not all(name in answers for name in names):
            continue
        if len(names) == 2 and answers[names[1]] - answers[names[0]] != 2:
            continue
        event = answers[names[0]] + offset - 1
        runs = graph.picks if phase == "pick" else graph.places
        if 0 <= event < len(runs) and runs[event]:
            output[key] = {"frames": [runs[event]["frame"]], "event_index": event}
    return output


def run(args):
    videos = {row["episode_id"]: row for row in json.loads(args.records.read_text())["episodes"]}
    groups = defaultdict(list)
    for key, row in question_index().items():
        groups[row["ep_id"]].append((key, row))
    args.out.mkdir(parents=True, exist_ok=True)
    reader, locator = None, None
    for number in args.episodes:
        path = args.out / f"ep_{number}.json"
        if path.is_file():
            continue
        raw = videos[number]
        prompts, bindings = plan(groups[f"ep_{number}"], args.mode)
        first, second = {}, {}
        if prompts:
            if reader is None:
                reader, locator = Reader(), load_locator(args.locator)
            _, frames = read_video(VIDEO / f"ep_{number}.mp4", 96)
            views = event_views(frames, raw["events"], locator)
            if views:
                graph = graph_from_record(raw, use_evidence=True)
                first = proposals(graph, bindings, choose(reader, views, prompts, False))
                second = proposals(graph, bindings, choose(reader, views, prompts, True))
        atomic_json(path, {"episode_id": number, "focused": first, "context": second})
        print(f"ep_{number}: focus {len(first)} / context {len(second)} of {len(bindings)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--locator", required=True, type=Path)
    parser.add_argument("--episodes", required=True, nargs="+", type=int)
    parser.add_argument("--mode", choices=("attributes", "relative", "both"), default="attributes")
    run(parser.parse_args())
