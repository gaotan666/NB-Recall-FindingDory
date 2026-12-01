"""Reread ambiguous metadata fields from the raw video with the frozen visual model."""

import argparse
import json
from pathlib import Path

from contact_crop_views import contact_views, load_locator
from generate import Reader, parse, read_video
from read_with_trained_model import VIDEO
from submission3_video_metadata import atomic_json, canonical

PROMPT = """Review the competing labels for one observed robot transfer. Match the small object
that actually moves to the gripper. Match the source and destination to the furniture surface
that directly supports the object at pickup or release. Use the wide views for the supporting
furniture and the close crops for the moved object. Judge only the requested fields and use
the offered labels exactly. Return unknown when the photos cannot distinguish the options.
Output one JSON object with the requested fields. /no_think"""


def assess(reader, locator, video, events):
    _, frames = read_video(video, 96)
    result = []
    for start in range(0, len(events), 4):
        group = events[start:start+4]
        pairs = [(event["pick_anchor"], event["place_anchor"]) for event in group]
        views = contact_views(locator, frames, pairs)
        pictures, jobs, fields = {}, [], []
        for event, (pick, place), (first, first_crop, second, second_crop) in zip(group, pairs, views, strict=True):
            options = {role: set(labels.values()) - {""} for role, labels in event["field_review_options"].items()}
            ids = []
            for image in (frames[max(0, pick-1)], first, first_crop, second,
                          second_crop, frames[min(95, place+1)]):
                frame_id = len(pictures)
                ids.append(frame_id)
                pictures[frame_id] = image
            instruction = "\n".join(f"{role}: {', '.join(sorted(choices))}, unknown"
                                     for role, choices in options.items())
            jobs.append([("Labels to decide\n" + instruction, []), ("Pickup context and object", ids[:3]),
                         ("Placement context and object", ids[3:])])
            fields.append(options)
        replies = reader.read_batch(jobs, pictures, PROMPT, size=280, max_tokens=80)
        for event, options, reply in zip(group, fields, replies, strict=True):
            answer = parse(reply)
            accepted = {role: canonical(value) for role, value in answer.items()
                        if role in options and isinstance(value, str) and canonical(value) in options[role]}
            result.append({"order": event["order"], "fields": accepted})
    return result


def run(args):
    videos = {row["episode_id"]: row for row in json.loads(args.records.read_text())["episodes"]}
    args.out.mkdir(parents=True, exist_ok=True)
    reader, locator = None, None
    for number in args.episodes:
        output = args.out / f"ep_{number}.json"
        if output.is_file():
            continue
        events = [event for event in videos[number]["events"] if event.get("field_review_options") and
                  all(type(event.get(k)) is int and 0 <= event[k] < 96 for k in ("pick_anchor", "place_anchor"))]
        rows = []
        if events:
            if reader is None:
                reader, locator = Reader(), load_locator(args.locator)
            rows = assess(reader, locator, VIDEO / f"ep_{number}.mp4", events)
        atomic_json(output, {"episodes": [{"episode_id": number, "field_reviews": rows}]})
        print(f"ep_{number}: {len(rows)} transfers and {sum(len(i['fields']) for i in rows)} field reads", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--locator", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    run(parser.parse_args())
