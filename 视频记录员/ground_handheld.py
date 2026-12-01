"""Identify carried objects from close crops, supervised with training replay boxes."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import itertools
import json
from pathlib import Path
import random

import joblib
import numpy as np
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer

from calibrate_visual_metadata import TRAIN, categories, normalize
from fit_rgb_labels import Encoder
from generate import read_video
from read_with_trained_model import MEMORY, ROOT, VIDEO
from train_action_detector import REPLAYS

OUT = ROOT / "输出/RGB识别"
CLASSIFIER = OUT / "handheld_classifier.joblib"


def chip(image, box):
    left, top, right, bottom = [value / 1000 for value in box]
    center_x, center_y = (left + right) / 2, (top + bottom) / 2
    radius = max(.055, max(right-left, bottom-top) * .75)
    w, h = image.size
    return image.crop((int(w * max(0, center_x-radius)), int(h * max(0, center_y-radius)),
                       int(w * min(1, center_x+radius)), int(h * min(1, center_y+radius))))


def suitable(box, depth):
    return (isinstance(box, list) and len(box) == 4 and
            (box[2]-box[0]) * (box[3]-box[1]) >= 210 and
            isinstance(depth, (float, int)) and .2 <= depth <= 1.2)


def prepare(episode, keep_boxes=False):
    number = int(episode["episode_id"])
    folder = REPLAYS / f"ep_{number}"
    path = folder / "observed.jsonl"
    if not path.is_file():
        return []
    labels = categories(episode)
    rows = [row for row in map(json.loads, path.open()) if row.get("collection_phase")]
    moves = [(i, row["oracle_action_name"]) for i, row in enumerate(rows)
             if row["oracle_action_name"] in {"snap_object", "desnap_object"}]
    if len(moves) != 2 * len(labels):
        return []
    samples = []
    for transfer, (label, _, _) in enumerate(labels):
        for index, _ in moves[2*transfer:2*transfer+2]:
            candidates = []
            for row in rows[max(0, index-15):index+16]:
                if not row.get("frame_ref"):
                    continue
                distance = abs(rows[index]["step"] - row["step"])
                source = folder / row["frame_ref"]
                for entity in row.get("visible_entities", []):
                    box, depth = entity.get("bbox_xyxy_1000"), entity.get("depth_m")
                    if (entity.get("kind") == "object" and normalize(entity["class"]) == label
                            and suitable(box, depth) and source.is_file()):
                        candidates.append((distance + 18*abs(depth-.55), source, box))
            if candidates:
                _, source, box = min(candidates)
                with Image.open(source) as img:
                    picture = img.convert("RGB")
                    if keep_boxes:
                        samples.append((number, label, picture.resize((112, 144)), box))
                    else:
                        samples.append((number, label, chip(picture, box)))
    return samples


def extract(args):
    with gzip.open(TRAIN, "rt") as handle:
        episodes = [ep for ep in json.load(handle)["episodes"]
                    if 160 <= int(ep["episode_id"]) <= 1000
                    and int(ep["episode_id"]) % 3 == args.shard]
    random.Random(751).shuffle(episodes)
    encoder = Encoder()
    all_samples = []
    with ThreadPoolExecutor(max_workers=8) as executor:
        collected = executor.map(prepare, episodes[:args.limit])
        while batch := list(itertools.islice(collected, 5)):
            samples = list(itertools.chain.from_iterable(batch))
            if not samples:
                continue
            vectors = encoder.features([image for _, _, image in samples])
            all_samples.extend((number, label, np.asarray(vector, dtype=np.float16))
                               for (number, label, _), vector in zip(samples, vectors, strict=True))
    path = OUT / f"handheld_train_{args.shard}.joblib"
    joblib.dump(all_samples, path)
    print(f"Saved {len(all_samples)} labelled crops to {path}", flush=True)


def fit():
    rows = [row for file in sorted(OUT.glob("handheld_train_*.joblib")) for row in joblib.load(file)]
    counts = Counter(label for ep, label, _ in rows if ep % 9)
    train = [(label, vector) for ep, label, vector in rows if ep % 9 and counts[label] >= 5]
    heldout = [(label, vector) for ep, label, vector in rows if not ep % 9]
    train_labels, train_vectors = zip(*train)
    dev_labels, dev_vectors = zip(*heldout)
    classifier = make_pipeline(Normalizer(), PCA(n_components=min(len(train)-1, 160), random_state=331),
                               LogisticRegression(C=18, max_iter=400))
    classifier.fit(np.asarray(train_vectors, dtype=np.float32), train_labels)
    probabilities = classifier.predict_proba(np.asarray(dev_vectors, dtype=np.float32))
    maximum = probabilities.max(axis=1)
    hit = classifier.classes_[probabilities.argmax(axis=1)] == dev_labels
    choices = [(threshold, int(mask.sum()), float(hit[mask].mean()))
               for threshold in (.55, .65, .75, .8, .85, .9)
               if (mask := maximum >= threshold).sum() >= 12 and hit[mask].mean() >= .80]
    threshold, accepted, precision = choices[0] if choices else (1., 0, None)
    audit = {"train": len(train), "heldout": len(heldout), "accuracy": float(hit.mean()),
             "threshold": threshold, "accepted": accepted, "precision": precision}
    joblib.dump({"classifier": classifier, "audit": audit}, CLASSIFIER)
    print(json.dumps(audit), flush=True)


def crops_for(episode, frames, event, dense=False):
    for phase, deltas in (("pick", (-1, 0, 1)), ("place", (-1, 0, 1))):
        center = event[f"{phase}_anchor"]
        if center is None:
            continue
        for index in sorted({min(95, max(0, center+d)) for d in deltas}):
            facts = [node["content"] for node in (episode[index].get("prediction") or {}).get("nodes", [])
                     if node.get("type") == "Fact"]
            boxes = [(entity.get("depth_m"), entity.get("bbox_xyxy_1000")) for entity in facts
                     if suitable(entity.get("bbox_xyxy_1000"), entity.get("depth_m"))]
            for depth, box in sorted(boxes, key=lambda row: row[0])[:3]:
                if (box[0]+box[2])/2 < 340 or (box[0]+box[2])/2 > 730 or box[3] < 480:
                    continue
                yield phase, index, chip(frames[index], box)
            if index == center:
                yield phase, index, chip(frames[index], [390, 490, 630, 840])
            if dense:
                # Check closeups along the center and lower part of the gripper.
                for x, y in itertools.product((425, 515, 605), (560, 710, 855)):
                    yield phase, index, chip(frames[index], [x-65, y-80, x+65, y+80])


def apply(args):
    bundle = joblib.load(CLASSIFIER)
    model = bundle["classifier"]
    threshold = bundle["audit"]["threshold"]
    encoder = Encoder()
    object_locator = None
    if args.locator:
        import torch
        from localize_transferred_object import HeldObjectLocator, predict_boxes

        object_locator = HeldObjectLocator().cuda().eval()
        object_locator.load_state_dict(torch.load(args.locator, map_location="cuda", weights_only=True))
    args.out.mkdir(parents=True, exist_ok=True)
    for number in args.episodes:
        ep = f"ep_{number}"
        seed = json.loads((args.records / f"{ep}.json").read_text())
        episode, = seed["episodes"]
        _, frames = read_video(VIDEO / f"{ep}.mp4", 96)
        obs = [json.loads(line) for line in (args.memory / ep / "observations.jsonl").open()]
        for index, event in enumerate(episode["events"]):
            rows = list(crops_for(obs, frames, event, args.dense_crops))
            if object_locator is not None:
                samples = [(phase, frame) for phase in ("pick", "place")
                           if (anchor := event[f"{phase}_anchor"]) is not None
                           for frame in sorted({min(95, max(0, anchor+offset)) for offset in (-1, 0, 1)})]
                if samples:
                    boxes = predict_boxes(object_locator, [frames[frame] for _, frame in samples])
                    rows.extend((phase, frame, chip(frames[frame], box))
                                for (phase, frame), guesses in zip(samples, boxes, strict=True) for box in guesses)
            if not rows:
                continue
            vectors = encoder.features([picture for _, _, picture in rows])
            probabilities = model.predict_proba(vectors)
            scores = {phase: probabilities[[i for i, row in enumerate(rows) if row[0] == phase]].max(axis=0)
                      for phase in ("pick", "place") if any(row[0] == phase for row in rows)}
            if len(scores) != 2:
                continue
            both = np.minimum(scores["pick"], scores["place"])
            order = np.argsort(-both)
            best, runner_up = [float(both[i]) for i in order[:2]]
            labels = [(str(model.classes_[i]), round(float(both[i]), 4)) for i in order[:4]]
            event["handheld_label_candidates"] = labels
            if best >= threshold and best - runner_up >= .20:
                label = labels[0][0]
                if object_locator is not None and normalize(event["object_category"]) != label:
                    for field in ("color", "shape", "material", "print_or_design", "functionality"):
                        event[field] = None
                event["object_category"] = label
                episode["candidate_objects"][index]["object_category"] = label
            event["visual_candidates"] = {**event.get("visual_candidates", {})}
            existing = dict(event["visual_candidates"].get("object_category", []))
            for name, confidence in labels:
                existing[name] = max(existing.get(name, 0), confidence)
            event["visual_candidates"]["object_category"] = sorted(existing.items(),
                                                                   key=lambda row: -row[1])[:6]
        episode["source"]["handheld_crop_classifier"] = "trained on RGB crop boxes from training replays"
        if object_locator is not None:
            episode["source"]["held_object_locator"] = str(args.locator)
        path = args.out / f"{ep}.json"
        path.write_text(json.dumps(seed, ensure_ascii=False, indent=2))
        print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["extract", "fit", "apply"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit", type=int, default=230)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--episodes", nargs="+", type=int, default=[])
    parser.add_argument("--dense-crops", action="store_true")
    parser.add_argument("--locator", type=Path)
    parser.add_argument("--memory", type=Path, default=MEMORY)
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args)
    elif args.mode == "fit":
        fit()
    elif args.records and args.out and args.episodes:
        apply(args)
    else:
        parser.error("apply requires --records, --out and --episodes")


if __name__ == "__main__":
    main()
