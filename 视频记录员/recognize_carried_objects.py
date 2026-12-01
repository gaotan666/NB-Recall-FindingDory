"""Recognize an object's category using the frames during one transfer."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from calibrate_visual_metadata import TRAIN, TRAIN_MEMORY, categories, detect_anchors, features, read_facts, window
from submission3_video_metadata import ARCHIVE, atomic_json, canonical

VALIDATION_MEMORY = ARCHIVE / "data/stage_c_video_memory/validation"


def candidates(facts, pick, place, vocabulary):
    if pick is None or place is None or place - pick < 3:
        return [], []
    near_pick, near_place = window(facts, pick), window(facts, place)
    carried = defaultdict(list)
    for frame in range(pick+1, place):
        for name, x, y, area, depth in facts[frame]:
            name = canonical(name)
            if name in vocabulary and abs(x-.5) <= .34 and y >= .37:
                carried[name].append((frame-pick, x, y, area, depth))
    names, vectors = [], []
    for name, entries in sorted(carried.items()):
        offsets = {row[0] for row in entries}
        if len(offsets) < 2:
            continue
        points = np.asarray(entries)
        before = {frame for frame in range(max(0, pick-5), pick)
                  if any(canonical(item[0]) == name for item in facts[frame])}
        after = {frame for frame in range(place+1, min(96, place+6))
                 if any(canonical(item[0]) == name for item in facts[frame])}
        names.append(name)
        vectors.append([*features(near_pick.get(name)), *features(near_place.get(name)),
                        *features(entries), len(offsets)/(place-pick-1),
                        sum(index+1 in offsets for index in offsets)/len(offsets),
                        float(points[:, 1].std()), float(points[:, 2].std()),
                        len(before), len(after)])
    return names, vectors


def examples(episode, vocabulary):
    number = episode["episode_id"]
    path = TRAIN_MEMORY / f"ep_{number}/observations.jsonl"
    if not path.is_file():
        return []
    actions, facts = read_facts(path)
    anchors = detect_anchors(actions)
    labels = [canonical(row[0]) for row in categories(episode)]
    if len(actions) != 96 or len(anchors) not in {2*len(labels), 2*len(labels)+1}:
        return []
    output = []
    for (pick, place), target in zip(zip(anchors[::2], anchors[1::2]), labels, strict=True):
        names, vectors = candidates(facts, pick, place, vocabulary)
        if names:
            output.append((names, vectors, target))
    return output


def fit(model_path):
    with gzip.open(TRAIN, "rt") as data:
        episodes = json.load(data)["episodes"]
    vocabulary = {canonical(row[0]) for episode in episodes for row in categories(episode)}
    scenes = {key: index for index, key in enumerate(sorted({row["scene_id"] for row in episodes}))}
    train_x, train_y, heldout = [], [], []
    with ThreadPoolExecutor(max_workers=12) as pool:
        rows = pool.map(partial(examples, vocabulary=vocabulary), episodes)
        for episode, observations in zip(episodes, rows, strict=True):
            if not scenes[episode["scene_id"]] % 5:
                heldout.extend(observations)
                continue
            for names, vectors, target in observations:
                train_x.extend(vectors)
                train_y.extend(name == target for name in names)
    model = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=16,
                                           min_samples_leaf=24, l2_regularization=1.0)
    model.fit(train_x, train_y)
    checked = []
    for names, vectors, target in heldout:
        scores = model.predict_proba(vectors)[:, 1]
        rank = np.argsort(-scores)
        best = scores[rank[0]]
        runner_up = scores[rank[1]] if len(rank) > 1 else 0.
        checked.append((best, best-runner_up, names[rank[0]] == target))
    threshold = 1.
    for cutoff in (.60, .70, .80, .85, .90, .95, .98):
        accepted = [right for p, margin, right in checked if p >= cutoff and margin >= .25]
        precision = sum(accepted)/len(accepted) if accepted else 0.
        print(f"threshold={cutoff}: selected={len(accepted)}, precision={precision:.3f}", flush=True)
        if threshold == 1. and len(accepted) >= 15 and precision >= .94:
            threshold = cutoff
    joblib.dump({"model": model, "threshold": threshold, "vocabulary": vocabulary}, model_path)
    print(f"Fitted {len(train_x)} candidates, validated on {len(checked)} transfers", flush=True)


def apply(model_path, source, output, replace_category):
    bundle = joblib.load(model_path)
    payload = json.loads(source.read_text())
    changed = 0
    for episode in payload["episodes"]:
        _, facts = read_facts(VALIDATION_MEMORY / f"ep_{episode['episode_id']}" / "observations.jsonl")
        for index, event in enumerate(episode["events"]):
            names, vectors = candidates(facts, event["pick_anchor"], event["place_anchor"], bundle["vocabulary"])
            if not names:
                continue
            scores = bundle["model"].predict_proba(vectors)[:, 1]
            order = np.argsort(-scores)
            best = int(order[0])
            margin = scores[best] - (scores[order[1]] if len(order) > 1 else 0.)
            if scores[best] < bundle["threshold"] or margin < .25:
                continue
            label, strength = names[best], float(scores[best])
            alternatives = event.setdefault("visual_candidates", {}).setdefault("object_category", [])
            event["visual_candidates"]["object_category"] = [[label, strength], *(
                row for row in alternatives if canonical(row[0]) != label)][:6]
            event["transport_observation"] = {"category": label, "confidence": strength}
            if replace_category and canonical(event.get("object_category")) != label:
                event["object_category"] = label
                episode["candidate_objects"][index]["object_category"] = label
            changed += 1
    atomic_json(output, payload)
    print(f"Found {changed} confident observations during object transport", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "apply"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replace-category", action="store_true")
    args = parser.parse_args()
    if args.action == "fit":
        fit(args.model)
    elif args.records and args.out:
        apply(args.model, args.records, args.out, args.replace_category)
    else:
        parser.error("apply requires --records and --out")
