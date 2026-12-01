"""Reconstruct properties of moved objects from RGB views without benchmark labels."""

import argparse
import json
from pathlib import Path

from contact_crop_views import contact_views, load_locator
from generate import Reader, read_video
from label_train_video_attributes import FIELDS, PROMPT, attribute_vocabulary, parse_properties
from read_with_trained_model import VIDEO
from submission3_video_metadata import atomic_json


def run(args):
    records = {row["episode_id"]: row for row in json.loads(args.records.read_text())["episodes"]}
    vocabulary = attribute_vocabulary()
    choices = "\n".join(f"{field} options: {', '.join(sorted(vocabulary[field]))}"
                        for field in FIELDS if field != "color")
    locator = load_locator(args.locator)
    reader = Reader()
    for number in args.episodes:
        output = args.out / f"ep_{number}.json"
        if output.is_file():
            continue
        record = records[number]
        _, frames = read_video(VIDEO / f"ep_{number}.mp4", 96)
        events = [event for event in record["events"] if all(event.get(key) in frames for key in
                                                            ("pick_anchor", "place_anchor"))]
        for start in range(0, len(events), 6):
            batch = events[start:start+6]
            views = contact_views(locator, frames, [(e["pick_anchor"], e["place_anchor"]) for e in batch])
            pictures, jobs = {}, []
            for event, images in zip(batch, views, strict=True):
                ids = []
                for picture in images:
                    ids.append(len(pictures))
                    pictures[ids[-1]] = picture
                hint = (f"Preliminary category: {event.get('object_category')}. "
                        "The photos are decisive if the category hint seems wrong.")
                jobs.append([(f"{hint}\n{choices}", []), ("Pickup wide and near", ids[:2]),
                             ("Placement wide and near", ids[2:])])
            results = reader.read_batch(jobs, pictures, PROMPT, size=336, max_tokens=96)
            for event, result in zip(batch, results, strict=True):
                labels = parse_properties(result, vocabulary)
                event["visual_attribute_reader"] = labels
                for field, value in labels.items():
                    if value:
                        event[field] = value
        record["source"]["properties_from_rgb_review"] = True
        atomic_json(output, {"format": "video_episode_record_v1", "episodes": [record]})
        print(f"ep_{number}: {len(events)} transfers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--locator", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", type=int, nargs="+", required=True)
    run(parser.parse_args())
