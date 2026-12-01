"""Normalize generated attributes and identify repeated furniture from training videos."""

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import itertools
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

from calibrate_visual_metadata import TRAIN, asset
from submission3_video_metadata import ATTRIBUTE_FIELDS, atomic_json, canonical

ROOT = Path(__file__).resolve().parent
PROPERTIES = ROOT.parent / "data/objects/object_attribute_annotation.csv"
TRAIN_FEATURES = ROOT / "输出/RGB识别"

VALUE_ALIASES = {
    "functionality": {
        "toy": "playing", "game": "playing", "play": "playing", "plaything": "playing",
        "eating": "nutrition", "food": "nutrition", "decorative": "decoration", "decor": "decoration",
        "drinking": "drinking", "illumination": "lighting",
    },
    "shape": {"cylinder": "cylindrical", "sphere": "spherical", "squared": "square"},
    "material": {"wooden": "wood", "ceramics": "ceramic", "metallic": "metal", "fabric": "cloth"},
}


def property_value(name, value):
    value = canonical(value)
    return VALUE_ALIASES.get(name, {}).get(value, value)


def features(first, second):
    left, left_phase, left_time = first
    right, right_phase, right_time = second
    left_full, left_crop = np.split(np.asarray(left, dtype=np.float32), 2)
    right_full, right_crop = np.split(np.asarray(right, dtype=np.float32), 2)

    def cosine(a, b):
        denominator = np.linalg.norm(a) * np.linalg.norm(b)
        return float(np.dot(a, b) / denominator) if denominator else 0.0

    full = cosine(left_full, right_full)
    crop = cosine(left_crop, right_crop)
    return [full, crop, max(full, crop), min(full, crop), abs(left_time-right_time),
            int(left_phase == right_phase)]


def fit(save):
    with gzip.open(TRAIN, "rt") as stream:
        episodes = {int(row["episode_id"]): row for row in json.load(stream)["episodes"]}
    allowed_assets = {asset(target) for ep in episodes.values() for target in ep["targets"]}
    values = defaultdict(Counter)
    vocabulary = defaultdict(set)
    with PROPERTIES.open() as stream:
        for row in csv.DictReader(stream):
            if asset(row["object_name"]) not in allowed_assets:
                continue
            name = canonical(row["object_category"])
            for field in ATTRIBUTE_FIELDS:
                value = property_value(field, row[field])
                if value:
                    values[name, field][value] += 1
                    vocabulary[field].add(value)
    embeddings = defaultdict(list)
    for path in sorted(TRAIN_FEATURES.glob("train_shard_*.joblib")):
        for ep, labels, encodings in joblib.load(path):
            embeddings[ep].append((labels, encodings))
    train_x, train_y, dev_x, dev_y = [], [], [], []
    scenes = {key: index for index, key in enumerate(sorted({ep["scene_id"] for ep in episodes.values()}))}
    for number, rows in embeddings.items():
        episode = episodes[number]
        if len(rows) != len(episode["targets"]):
            continue
        observations = []
        supports = zip(episode["target_receptacles"], episode["goal_receptacles"], strict=True)
        for index, ((labels, encodings), names) in enumerate(zip(rows, supports, strict=True)):
            for phase in (0, 1):
                observations.append((canonical(labels[phase+1]), names[phase][0],
                                     (encodings[phase+1], phase, index / max(1, len(rows)-1))))
        x, y = (dev_x, dev_y) if scenes[episode["scene_id"]] % 5 == 0 else (train_x, train_y)
        for left, right in itertools.combinations(observations, 2):
            if left[0] == right[0]:
                x.append(features(left[2], right[2]))
                y.append(left[1] == right[1])
    recognizer = HistGradientBoostingClassifier(max_iter=120, max_leaf_nodes=10,
                                                min_samples_leaf=16, l2_regularization=1.)
    recognizer.fit(train_x, train_y)
    p = recognizer.predict_proba(dev_x)[:, 1]
    gold = np.asarray(dev_y)
    choices = [(cutoff, int(chosen.sum()), round(float(gold[chosen].mean()), 3)) for cutoff in
               (.5, .6, .7, .8, .9, .95)
               if (chosen := p >= cutoff).sum() >= 20 and gold[chosen].mean() >= .82]
    cutoff, accepted, precision = choices[0] if choices else (1.0, 0, None)
    save.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"values": dict(values), "vocabulary": dict(vocabulary),
                 "recognizer": recognizer, "cutoff": cutoff}, save)
    print(json.dumps({"train_pairs": len(train_x), "holdout_pairs": len(dev_x),
                      "cutoff": cutoff, "accepted_holdout": accepted, "heldout_precision": precision},
                     ensure_ascii=False), flush=True)


def enrich_attributes(events, fitted):
    for event in events:
        name = canonical(event.get("object_category"))
        classes = {canonical(label): float(score) for label, score
                   in event.get("visual_candidates", {}).get("object_category", [])}
        if name:
            classes[name] = max(classes.get(name, 0), .58)
        for possible in (event.get("vlm_object_category"), event.get("unprompted_object_category"),
                         event.get("trained_reader", {}).get("object_category")):
            if possible:
                key = canonical(possible)
                classes[key] = min(1., classes.get(key, .24) + .12)
        alternatives = {}
        for field in ATTRIBUTE_FIELDS:
            current = property_value(field, event.get(field))
            observed = fitted["values"].get((name, field), {})
            ordered = Counter(observed).most_common(1)
            support = sum(observed.values())
            if ordered and support >= 2:
                label, count = ordered[0]
                confidence = count / support
                if confidence >= .88 or (current not in fitted["vocabulary"][field] and confidence >= .65):
                    current = label
            event[field] = current or None
            evidence = {}
            for candidate, visual_strength in classes.items():
                priors = fitted["values"].get((candidate, field), {})
                total = sum(priors.values())
                if total >= 2:
                    for label, count in priors.items():
                        weight = visual_strength * count/total
                        evidence[label] = max(evidence.get(label, 0.), weight)
            alternatives[field] = [
                [label, round(weight, 4)] for label, weight in
                sorted(evidence.items(), key=lambda item: -item[1])[:4]
            ]
        event["attribute_hypotheses"] = alternatives


def enrich_instances(events, local_features, fitted):
    if fitted["cutoff"] >= 1.0:
        return
    surfaces = []
    for order, event in enumerate(events):
        anchors = event["pick_anchor"], event["place_anchor"]
        nearby = [pair for pair in local_features if all(
            current is not None and abs(reference-current) <= 2
            for reference, current in zip(pair, anchors, strict=True))]
        if not nearby:
            continue
        pair = min(nearby, key=lambda p: sum(abs(a-b) for a,b in zip(p, anchors, strict=True)))
        vectors = local_features[pair]
        if vectors is None:
            continue
        event.setdefault("estimated_entities", {})
        for phase, role in enumerate(("start_receptacle", "goal_receptacle")):
            name = canonical(event.get(role))
            if name:
                surfaces.append((order, role, name, (vectors[phase+1], phase, anchors[phase] / 95)))
    roots = list(range(len(surfaces)))

    def find(index):
        while roots[index] != index:
            index = roots[index]
        return index

    pairs = [(i, j) for i, j in itertools.combinations(range(len(surfaces)), 2)
             if surfaces[i][2] == surfaces[j][2]]
    if not pairs:
        return
    scores = fitted["recognizer"].predict_proba(
        [features(surfaces[i][3], surfaces[j][3]) for i, j in pairs])[:, 1]
    for (i, j), confidence in zip(pairs, scores, strict=True):
        if confidence >= fitted["cutoff"]:
            roots[find(j)] = find(i)
    for index, (event, role, name, _) in enumerate(surfaces):
        events[event]["estimated_entities"][role] = f"estimated_surface_{name}_{find(index)}"


def apply(records, rgb, model, output):
    fitted = joblib.load(model)
    payload = json.loads(records.read_text())
    for episode in payload["episodes"]:
        events = episode["events"]
        enrich_attributes(events, fitted)
        with_features = joblib.load(rgb / f"ep_{episode['episode_id']}.joblib")
        enrich_instances(events, with_features, fitted)
        episode["source"]["attribute_and_instance_enrichment"] = "training video labels and RGB embeddings"
    atomic_json(output, payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "apply"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--rgb", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.mode == "fit":
        fit(args.model)
    elif args.records and args.rgb and args.out:
        apply(args.records, args.rgb, args.model, args.out)
    else:
        parser.error("apply requires --records, --rgb and --out")


if __name__ == "__main__":
    main()
