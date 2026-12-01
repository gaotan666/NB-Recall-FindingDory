"""Prepare RGB transfer examples aligned to actions in the training replays."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path
import random

from calibrate_visual_metadata import ROLES, TRAIN, asset, categories
from contact_crop_views import prepare as add_contact_views
from train_episode_reader import FIELDS

REPLAYS = TRAIN.parents[3] / "sim_replay/train"


def extract(episode, teaching):
    number = int(episode["episode_id"])
    folder = REPLAYS / f"ep_{number}"
    observed = folder / "observed.jsonl"
    if not observed.is_file():
        return []
    with observed.open() as stream:
        rows = [row for row in map(json.loads, stream) if row.get("collection_phase")]
    sequence = [(row["step"], row.get("oracle_action_name")) for row in rows
                if row.get("oracle_action_name") in {"snap_object", "desnap_object"}]
    names = episode["targets"]
    if [action for _, action in sequence] != ["snap_object", "desnap_object"] * len(names):
        return []
    frames = {row["step"]: (folder / row["frame_ref"]).resolve() for row in rows
              if row.get("frame_ref") and row.get("manipulation_mode")}
    examples = []
    for name, roles, pick, place in zip(names, categories(episode), sequence[::2], sequence[1::2], strict=True):
        pick, place = pick[0], place[0]
        if pick not in frames or place not in frames:
            continue
        before = max((step for step in frames if 0 < pick - step <= 8), default=pick)
        after = min((step for step in frames if 0 < step - place <= 8), default=place)
        paths = [frames[step] for step in (before, pick, place, after)]
        if not all(path.is_file() for path in paths):
            continue
        target = dict(zip(ROLES, roles, strict=True))
        labels = teaching.get(asset(name), {})
        target.update({field: labels.get(field) for field in FIELDS})
        examples.append({"episode": number, "paths": list(map(str, paths)), "target": target,
                         "source": "train_replay_actions"})
    return examples


def prepare(args):
    with gzip.open(TRAIN, "rt") as stream:
        episodes = json.load(stream)["episodes"]
    annotations = {row["train_asset"]: row["attributes"] for file in sorted(args.labels.glob("shard*.jsonl"))
                   for row in map(json.loads, file.open())}
    wide = args.out / "wide"
    wide.mkdir(parents=True, exist_ok=True)
    sets = {"train": [], "heldout_train": []}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for rows in pool.map(partial(extract, teaching=annotations), episodes):
            for row in rows:
                split = "heldout_train" if row["episode"] % 9 == 0 else "train"
                sets[split].append(row)
    for split, rows in sets.items():
        if not rows:
            raise ValueError(f"No aligned training replays for {split}")
        (wide / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print(f"Exact action frames: {len(rows)} {split} transfers", flush=True)
    near = args.out / "replay_near"
    add_contact_views(wide, near, args.locator)
    for split in sets:
        aligned = json.loads((near / f"{split}.json").read_text())
        sampled = json.loads((args.original / f"{split}.json").read_text())
        if split == "train":
            sampled = random.Random(2719).sample(sampled, min(len(sampled), len(aligned) // 2))
        (args.out / f"{split}.json").write_text(json.dumps(aligned + sampled, ensure_ascii=False))
        print(f"Merged {split}: {len(aligned)} aligned and {len(sampled)} original transfers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--locator", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    prepare(parser.parse_args())
