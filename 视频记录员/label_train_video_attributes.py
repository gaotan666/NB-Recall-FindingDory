"""Generate attribute supervision from training videos, grouped by train asset."""

import argparse
import collections
import csv
import gzip
import json
from pathlib import Path

from contact_crop_views import open_image
from generate import Reader, parse
from submission3_video_metadata import atomic_json, canonical

ROOT = Path(__file__).resolve().parent.parent
EPISODES = ROOT / "data/findingdory-habitat/findingdory/train/episodes.json.gz"
ONTOLOGY = ROOT / "data/objects/object_attribute_annotation.csv"
FIELDS = ("color", "shape", "material", "print_or_design", "functionality")
PROMPT = """Annotate the small object the robot moves, using both whole views and closeups.
Use evidence of the moved object, never the surface or gripper. Recognize the
two views as the same object. Shape examples: cuboidal for a solid box or book,
rectangular or square for flat plates or cards, concave for a bowl, cylindrical
for a bottle body, spherical for a ball or apple. Describe only colors that
actually appear on the object. Use two main colors joined with and if two are
important. Use null for absent or invisible attributes rather than guessing.
Return only JSON with the five values in this fixed order:
{"properties":["color","shape","material","print/design","functionality"]}.
Use the vocabulary provided for shape, material, designs and functionality.
/no_think"""


def inventories(directory):
    with gzip.open(EPISODES, "rt") as stream:
        by_episode = {int(episode["episode_id"]): list(episode["targets"])
                      for episode in json.load(stream)["episodes"]}
    result = {}
    for split in ("train", "heldout_train"):
        rows = json.loads((directory / f"{split}.json").read_text())
        sizes = collections.Counter(row["episode"] for row in rows)
        seen = collections.Counter()
        for row in rows:
            episode = row["episode"]
            index = seen[episode]
            seen[episode] += 1
            if sizes[episode] == len(by_episode[episode]):
                row["train_asset"] = by_episode[episode][index].rsplit("_:", 1)[0]
        result[split] = rows
    return result


def plan(source, output):
    groups = collections.defaultdict(list)
    for row in inventories(source)["train"]:
        pick, place = [Path(row["paths"][i]).parent.name for i in (1, 3)]
        if row.get("train_asset") and pick == place == "close_views":
            groups[row["train_asset"]].append(row)
    selections = []
    for key, group in sorted(groups.items()):
        # Spread views across two clips with the same labelled training asset.
        first, last = group[0], group[-1]
        selections.append({"train_asset": key, "category": first["target"]["object_category"],
                           "paths": [first["paths"][0], first["paths"][1],
                                     last["paths"][2], last["paths"][3]]})
    atomic_json(output, selections)
    print(f"Prepared {len(selections)} distinct training objects", flush=True)


def attribute_vocabulary():
    with ONTOLOGY.open() as table:
        vocabulary = {field: set() for field in FIELDS}
        for row in csv.DictReader(table):
            for field in FIELDS:
                if item := canonical(row[field]):
                    vocabulary[field].add(item)
    return vocabulary


def parse_properties(response, vocabulary):
    values = parse(response).get("properties", [])
    props = dict.fromkeys(FIELDS)
    if isinstance(values, list) and len(values) == len(FIELDS):
        for field, value in zip(FIELDS, values, strict=True):
            value = canonical(value) if isinstance(value, str) else ""
            if value and value not in {"null", "unknown", "none"} and (
                field == "color" or value in vocabulary[field]
            ):
                props[field] = value
    return props


def label(plan_file, output, shards, shard, limit, quantized):
    vocabulary = attribute_vocabulary()
    vocab_text = "\n".join(f"{field} options: {', '.join(sorted(vocabulary[field]))}"
                           for field in FIELDS if field != "color")
    items = json.loads(plan_file.read_text())[shard::shards]
    items = items[:limit] if limit else items
    output.parent.mkdir(parents=True, exist_ok=True)
    existing = {row["train_asset"] for row in map(json.loads, output.open())} if output.exists() else set()
    items = [row for row in items if row["train_asset"] not in existing]
    reader = Reader(quantized=quantized)
    with output.open("a") as stream:
        for start in range(0, len(items), 6):
            batch = items[start:start+6]
            pictures, jobs = {}, []
            for row in batch:
                ids = []
                for path in row["paths"]:
                    ids.append(len(pictures))
                    pictures[ids[-1]] = open_image(ROOT / path)
                jobs.append([(f"Training object category: {row['category']}\n{vocab_text}", []),
                             ("Pickup: wide then near", ids[:2]), ("Placement: wide then near", ids[2:])])
            raw = reader.read_batch(jobs, pictures, PROMPT, size=336, max_tokens=96)
            for row, response in zip(batch, raw, strict=True):
                props = parse_properties(response, vocabulary)
                stream.write(json.dumps({"train_asset": row["train_asset"], "attributes": props},
                                        ensure_ascii=False) + "\n")
            stream.flush()
            if start % 30 == 0:
                print(f"Labelled {min(start+6, len(items))}/{len(items)} training objects", flush=True)


def combine(source, labels, destination):
    teaching = {row["train_asset"]: row["attributes"] for path in sorted(labels.glob("shard*.jsonl"))
                for row in map(json.loads, path.open())}
    rows = inventories(source)
    labelled = 0
    for item in rows["train"]:
        label = teaching.get(item.pop("train_asset", None), {})
        labelled += any(label.values())
        for field, value in label.items():
            if value and not item["target"].get(field):
                item["target"][field] = value
    for row in rows["heldout_train"]:
        row.pop("train_asset", None)
    for split, items in rows.items():
        atomic_json(destination / f"{split}.json", items)
    print(f"Training images supplied attributes for {labelled}/{len(rows['train'])} transfers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "label", "combine"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--quantized", action="store_true")
    args = parser.parse_args()
    if args.mode == "plan":
        plan(args.source, args.out)
    elif args.mode == "label":
        label(args.plan, args.out, args.shards, args.shard, args.limit, args.quantized)
    else:
        combine(args.source, args.labels, args.out)
