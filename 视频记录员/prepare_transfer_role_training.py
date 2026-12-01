"""Use verified object crops to train the three transfer roles from RGB."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
import random

from PIL import Image

from calibrate_visual_metadata import normalize
from ground_handheld import chip, suitable
from prepare_replay_transfer_reader import REPLAYS
from train_episode_reader import FIELDS


def crops(rows, out):
    directory = REPLAYS / f"ep_{rows[0][0]['episode']}"
    with (directory / "observed.jsonl").open() as stream:
        frames = {row["step"]: row for row in map(json.loads, stream) if row.get("frame_ref")}
    result = []
    for wide, near in rows:
        expected = near["target"]["object_category"]
        paths = list(near["paths"])
        replaced = 0
        for phase, location in enumerate(wide["paths"][1:3]):
            step = int(Path(location).stem)
            alternatives = []
            for offset in (0, -1, 1, -3, 3, -6, 6):
                frame = frames.get(step+offset, {})
                entities = [item for item in frame.get("visible_entities", [])
                            if item.get("kind") == "object" and normalize(item.get("class")) == expected]
                if len(entities) != 1:
                    continue
                item, = entities
                box, depth = item.get("bbox_xyxy_1000"), item.get("depth_m")
                path = directory / frame["frame_ref"]
                if suitable(box, depth) and path.is_file():
                    alternatives.append((abs(offset) + 8*abs(depth-.6), path, box))
            if not alternatives:
                continue
            _, path, box = min(alternatives)
            destination = out / f"ep_{wide['episode']}_{step}_{phase}.jpg"
            with Image.open(path) as image:
                chip(image.convert("RGB"), box).save(destination, quality=92)
            paths[phase*2+1] = str(destination.resolve())
            replaced += 1
        result.append(roles_only({**near, "paths": paths, "verified_crops": replaced}))
    return result


def roles_only(example):
    return {**example, "target": {**example["target"], **dict.fromkeys(FIELDS)}}


def prepare(source, destination):
    chips = destination / "verified_crops"
    chips.mkdir(parents=True, exist_ok=True)
    for name in ("train", "heldout_train"):
        wide, near, mixture = [json.loads(path.read_text()) for path in (
            source / "wide" / f"{name}.json", source / "replay_near" / f"{name}.json",
            source / f"{name}.json")]
        grouped = defaultdict(list)
        for a, b in zip(wide, near, strict=True):
            if a["episode"] != b["episode"] or a["target"] != b["target"]:
                raise ValueError("The wide and near replay records are misaligned")
            grouped[a["episode"]].append((a, b))
        result = []
        with ThreadPoolExecutor(max_workers=12) as pool:
            for batch in pool.map(partial(crops, out=chips), grouped.values()):
                result.extend(batch)
        # Retain predicted crops and public-training video examples for visual conditions at inference.
        count = sum(bool(row["verified_crops"]) for row in result)
        if name == "train":
            result.extend(roles_only(row) for row in random.Random(309).sample(near, len(near)//3))
        result.extend(roles_only(row) for row in mixture[len(near):])
        (destination / f"{name}.json").write_text(json.dumps(result, ensure_ascii=False))
        print(f"{name}: {len(result)} transfer examples, {count} with simulator-verified object crops", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.replay_data, args.out)
