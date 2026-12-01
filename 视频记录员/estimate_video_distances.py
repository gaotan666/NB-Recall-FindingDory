"""Learn how far each observed transfer surface is from the video's last view."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import json
from pathlib import Path
import random

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingRegressor

from calibrate_visual_metadata import TRAIN, TRAIN_MEMORY
from fit_rgb_labels import anchors
from generate import read_video
from read_with_trained_model import ROOT, VIDEO

MODEL = ROOT / "输出/RGB识别/end_distance.joblib"


def describe(picture):
    # Discount the clock overlay and the lower border containing the robot base.
    rgb = np.asarray(picture.resize((24, 24)), dtype=np.float32)[3:20] / 255.
    segments = [rgb, rgb[:8], rgb[8:], rgb[:, :12], rgb[:, 12:]]
    blocks = []
    for pixels in segments:
        colors = pixels.reshape(-1, 3)
        hist = [np.histogram(colors[:, channel], bins=8, range=(0, 1))[0] / len(colors)
                for channel in range(3)]
        blocks.append(np.asarray(hist))
    return np.stack(blocks)


def inputs(images, events):
    frames = sorted(images)
    end = [describe(images[i]) for i in frames[-4::2]]
    result = []
    for ordinal, pair in enumerate(events):
        for phase, index in enumerate(pair):
            if index is None:
                result.append(None)
                continue
            look = [describe(images[max(frames[0], min(frames[-1], index+offset))])
                    for offset in (-1, 0, 1)]
            score = np.asarray([abs(a-b).sum(axis=2).mean(axis=1) for a in look for b in end])
            result.append([ordinal / len(events), index / frames[-1], len(events), phase,
                           *score.min(axis=0), *score.mean(axis=0),
                           *score[-1], *np.asarray(look[1])[:, :, :2].ravel()])
    return result


def prepare(episode):
    ep = int(episode["episode_id"])
    folder = TRAIN_MEMORY / f"ep_{ep}"
    if not (folder / "observations.jsonl").is_file() or not episode.get("nav_goal_pos"):
        return None
    # Match the pair sequence to the known transfer order only in the training set.
    count = len(episode["targets"])
    points = anchors(folder / "observations.jsonl")
    if len(points) not in (count*2, count*2+1):
        return None
    sequence = list(zip(points[::2], points[1::2]))
    wanted = {min(95, max(0, frame+d)) for pair in sequence for frame in pair for d in (-1, 0, 1)}
    wanted.update(range(92, 96))
    files = {index: folder / f"clip_{index:02d}.jpg" for index in wanted}
    if any(not path.is_file() for path in files.values()):
        return None
    images = {}
    for index, path in files.items():
        with Image.open(path) as im:
            images[index] = im.convert("RGB")
    features = inputs(images, sequence)
    recs = [{row["object_name"]: row.get("position") for row in episode[role]}
            for role in ("candidate_start_receps", "candidate_goal_receps")]
    robot = np.asarray(episode["nav_goal_pos"], dtype=float)[[0, 2]]
    distances = []
    for names in zip(episode["target_receptacles"], episode["goal_receptacles"], strict=True):
        for recipes, name in zip(recs, names, strict=True):
            value = recipes.get(name[0])
            if value is None:
                return None
            distances.append(float(np.linalg.norm(np.asarray(value)[[0, 2]] - robot)))
    return ep, features, distances


def train(args):
    with gzip.open(TRAIN, "rt") as handle:
        available = json.load(handle)["episodes"]
    random.Random(342).shuffle(available)
    with ThreadPoolExecutor(max_workers=10) as pool:
        examples = [entry for entry in pool.map(prepare, available[:args.limit]) if entry is not None]
    training = [row for row in examples if row[0] % 9]
    heldout = [row for row in examples if not row[0] % 9]
    x = np.asarray([row for _, features, _ in training for row in features])
    y = np.asarray([target for _, _, distances in training for target in distances])
    model = HistGradientBoostingRegressor(learning_rate=.07, max_iter=180, max_leaf_nodes=19,
                                          min_samples_leaf=28, l2_regularization=1.5, random_state=347)
    model.fit(x, y)
    summary = []
    for _, X, target in heldout:
        predicted = model.predict(X)
        for first in (0, 1):
            expected = int(np.argmax(target[first::2]))
            values = predicted[first::2]
            base = max(range(len(values)), key=lambda i: -i)
            summary.append((int(np.argmax(values)) == expected, base == expected))
    accuracy, first = np.mean(summary, axis=0)
    joblib.dump({"model": model, "train_episodes": len(training), "heldout_episodes": len(heldout),
                 "heldout_farthest_accuracy": float(accuracy), "first_action_accuracy": float(first)}, MODEL)
    print(f"Train: {len(training)} videos, heldout: {len(heldout)} videos. "
          f"Farthest={accuracy:.3f}, first-action baseline={first:.3f}", flush=True)


def apply(args):
    bundle = joblib.load(MODEL)
    args.out.mkdir(exist_ok=True, parents=True)
    for path in sorted(args.records.glob("ep_*.json")):
        payload = json.loads(path.read_text())
        record, = payload["episodes"]
        _, images = read_video(VIDEO / f"{path.stem}.mp4", 96)
        events = record["events"]
        frames = [(event.get("pick_anchor"), event.get("place_anchor")) for event in events]
        values = inputs(images, frames)
        for index, event in enumerate(events):
            event["estimated_end_distance"] = {}
            for phase_index, phase in enumerate(("pick", "place")):
                entry = values[2 * index + phase_index]
                if entry is not None:
                    estimate = bundle["model"].predict([entry])[0]
                    event["estimated_end_distance"][phase] = round(float(estimate), 3)
        record["source"]["estimated_end_distance"] = "RGB appearance and order, fitted on training scenes"
        (args.out / path.name).write_text(json.dumps(payload, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "apply"])
    parser.add_argument("--limit", type=int, default=1250)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "train":
        train(args)
    elif args.records and args.out:
        apply(args)
    else:
        parser.error("apply requires --records and --out")


if __name__ == "__main__":
    main()
