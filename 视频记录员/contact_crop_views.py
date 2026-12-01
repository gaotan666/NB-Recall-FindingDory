"""Build matched wide and close views of the moved object for training and inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

from PIL import Image
import torch

from localize_transferred_object import HeldObjectLocator, predict_boxes


def load_locator(path):
    locator = HeldObjectLocator().cuda().eval()
    locator.load_state_dict(torch.load(path, map_location="cuda", weights_only=True))
    return locator


def crop_contact(image, boxes):
    from ground_handheld import chip

    return chip(image, boxes[0])


def contact_views(locator, pictures, pairs):
    chosen = [pictures[index] for pair in pairs for index in pair]
    boxes = predict_boxes(locator, chosen)
    views = []
    for first in range(0, len(chosen), 2):
        pick, place = chosen[first:first+2]
        views.append([pick, crop_contact(pick, boxes[first]),
                      place, crop_contact(place, boxes[first+1])])
    return views


def open_image(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def prepare(source, destination, locator_path):
    sets = {split: json.loads((source / f"{split}.json").read_text())
            for split in ("train", "heldout_train")}
    folder = destination / "close_views"
    folder.mkdir(parents=True, exist_ok=True)
    paths = sorted({row["paths"][i] for split, rows in sets.items() for n, row in enumerate(rows)
                    if split != "train" or n % 4 != 0 for i in (1, 2)})
    output = {path: folder / f"{hashlib.sha256(path.encode()).hexdigest()[:24]}.jpg" for path in paths}
    pending = [path for path in paths if not output[path].is_file()]
    locator = load_locator(locator_path) if pending else None
    with ThreadPoolExecutor(max_workers=8) as workers:
        for start in range(0, len(pending), 128):
            batch = pending[start:start+128]
            pictures = list(workers.map(open_image, batch))
            boxes = predict_boxes(locator, pictures)
            for path, image, box in zip(batch, pictures, boxes, strict=True):
                cropped = crop_contact(image, box)
                temporary = output[path].with_suffix(".tmp")
                cropped.save(temporary, format="JPEG", quality=92)
                temporary.replace(output[path])
            if start % 1024 == 0:
                print(f"Contact images {min(start+len(batch), len(pending))}/{len(pending)}", flush=True)
    for split, rows in sets.items():
        for index, row in enumerate(rows):
            if split == "train" and index % 4 == 0:
                continue
            pick, place = row["paths"][1:3]
            row["paths"] = [pick, str(output[pick].resolve()), place, str(output[place].resolve())]
        (destination / f"{split}.json").write_text(json.dumps(rows, ensure_ascii=False))
        print(f"Saved {len(rows)} {split} transfers", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    parser.add_argument("--locator", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.source, args.destination, args.locator)
