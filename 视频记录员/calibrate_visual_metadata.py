"""Train category selection from RGB-derived Stage A facts and train annotations."""

import argparse
import collections
import csv
import gzip
import itertools
import json
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
ROLES = ("object_category", "start_receptacle", "goal_receptacle")
ACTIVE = {"snap_object", "desnap_object", "full_body_action", "manipulation_mode", "empty_action"}
TRAIN = PROJECT / "data/findingdory-habitat/findingdory/train/episodes.json.gz"
TRAIN_MEMORY = PROJECT / "data/stage_c_video_memory/train"
MODEL = ROOT / "输出/离线小测/visual_calibration.joblib"


def normalize(name):
    if not isinstance(name, str):
        return ""
    name = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    aliases = {"sofa": "couch", "shelf": "shelves", "washing_machine": "washer_dryer",
               "washer": "washer_dryer", "dresser": "chest_of_drawers", "cell_phone": "cellphone"}
    return aliases.get(name, name)


def read_facts(path):
    actions, facts = [], []
    with path.open() as handle:
        for frame, line in enumerate(handle):
            row = json.loads(line)
            if row["clip_index"] != frame:
                raise ValueError(f"Unexpected frame index in {path}")
            nodes = (row.get("prediction") or {}).get("nodes", [])
            action = next((node["content"].get("action") for node in nodes
                           if node.get("type") == "Event"), None)
            actions.append(action)
            frame_facts = []
            for node in nodes:
                if node.get("type") != "Fact":
                    continue
                entry = node.get("content", {})
                category = normalize(entry.get("category"))
                box = entry.get("bbox_xyxy_1000")
                if not category or not isinstance(box, list) or len(box) != 4:
                    continue
                if not all(isinstance(value, (int, float)) for value in box):
                    continue
                x1, y1, x2, y2 = np.clip(np.asarray(box, dtype=np.float32) / 1000, 0, 1)
                if x2 <= x1 or y2 <= y1:
                    continue
                depth = entry.get("depth_m")
                if not isinstance(depth, (int, float)) or not 0 < depth < 30:
                    depth = 30.0
                frame_facts.append((category, (x1+x2)/2, (y1+y2)/2, (x2-x1)*(y2-y1), depth))
            facts.append(frame_facts)
    return actions, facts


def detect_anchors(actions):
    anchors = []
    for active, group in itertools.groupby(enumerate(actions), key=lambda item: item[1] in ACTIVE):
        segment = list(group)
        if active and any(action != "empty_action" for _, action in segment):
            explicit = [index for index, action in segment if action in {"snap_object", "desnap_object"}]
            anchors.append(explicit[0] if explicit else segment[len(segment)//2][0])
    return anchors


def window(facts, anchor):
    entries = collections.defaultdict(list)
    if anchor is None:
        return entries
    for index in range(max(0, anchor-4), min(len(facts), anchor+5)):
        for name, x, y, area, depth in facts[index]:
            entries[name].append((index-anchor, x, y, area, depth))
    return entries


def features(items):
    if not items:
        return [0., 0., 0., 0., 5., 1., 1., 0., 0., 30., 30.]
    data = np.asarray(items, dtype=np.float32)
    offsets, x, y, size, depth = data.T
    return [
        len(set(offsets)), len(set(offsets[offsets < 0])),
        len(set(offsets[offsets > 0])), int(0 in offsets),
        min(abs(offsets)), min(abs(x-.5)), min(abs(y-.72)),
        max(size), float(np.median(size)), min(depth), float(np.median(depth)),
    ]


def make_candidates(facts, pick, place, role, vocabulary):
    pick_seen, place_seen = window(facts, pick), window(facts, place)
    pool = (pick_seen.keys() | place_seen.keys() if role == "object_category" else
            pick_seen.keys() if role == "start_receptacle" else place_seen.keys())
    seen = sorted(pool & vocabulary)
    return seen, [features(pick_seen.get(name)) + features(place_seen.get(name)) for name in seen]


def visual_positions(path):
    positions = collections.defaultdict(list)
    with path.open() as handle:
        for line in handle:
            row = json.loads(line)
            frame = row["clip_index"]
            for node in (row.get("prediction") or {}).get("nodes", []):
                if node.get("type") != "Fact":
                    continue
                entry = node.get("content", {})
                name = normalize(entry.get("category"))
                point = entry.get("estimated_position")
                depth = entry.get("depth_m")
                if (name and isinstance(point, list) and len(point) == 3 and
                        all(isinstance(x, (int, float)) and np.isfinite(x) for x in point) and
                        isinstance(depth, (int, float)) and 0 < depth < 2.5):
                    positions[name].append((frame, np.asarray(point, dtype=float), depth))
    return positions


def estimate_position(positions, label, anchor):
    if not label or anchor is None:
        return None
    nearby = [(frame, position, depth) for frame, position, depth in positions.get(label, ())
              if abs(frame - anchor) <= 2]
    if not nearby:
        return None
    nearest = min(nearby, key=lambda row: (abs(row[0] - anchor), row[2]))[1]
    consistent = [(frame, point) for frame, point, _ in nearby if np.linalg.norm(point - nearest) <= .45]
    if len({frame for frame, _ in consistent}) < 2:
        return None
    return [round(float(x), 3) for x in np.median([point for _, point in consistent], axis=0)]


def last_view_position(positions):
    last = [(index, point, depth) for items in positions.values()
            for index, point, depth in items if index >= 94]
    if not last:
        return None
    index = max(row[0] for row in last)
    points = sorted((row for row in last if row[0] == index), key=lambda row: row[2])[:3]
    if points[0][2] > 1.5:
        return None
    center = np.average([p for _, p, _ in points], axis=0,
                        weights=[1 / (depth * depth) for _, _, depth in points])
    return [round(float(x), 3) for x in center]


def asset(name):
    return re.sub(r"_:\d+$", "", name.split("|")[0].removesuffix(".object_config.json"))


def categories(episode):
    objects = {asset(row["object_name"]): row["object_category"] for row in episode["candidate_objects"]}
    starts = {row["object_name"]: row["object_category"] for row in episode["candidate_start_receps"]}
    goals = {row["object_name"]: row["object_category"] for row in episode["candidate_goal_receps"]}
    ordered = zip(episode["targets"], episode["target_receptacles"], episode["goal_receptacles"], strict=True)
    return [tuple(map(normalize, (objects[asset(obj)], starts[start[0]], goals[goal[0]])))
            for obj, start, goal in ordered]


def attribute_priors(episodes):
    attrs = ("color", "shape", "material", "print_or_design", "functionality")
    train_assets = {asset(name) for episode in episodes for name in episode["targets"]}
    path = PROJECT / "data/objects/object_attribute_annotation.csv"
    counts = collections.defaultdict(collections.Counter)
    with path.open() as handle:
        for item in csv.DictReader(handle):
            if asset(item["object_name"]) not in train_assets:
                continue
            category = normalize(item.get("object_category"))
            for name in attrs:
                value = normalize(item.get(name))
                if category and value:
                    counts[category, name][value] += 1
    result = collections.defaultdict(dict)
    for (category, field), choices in counts.items():
        value, top = choices.most_common(1)[0]
        total = sum(choices.values())
        if total >= 5 and top / total >= .85:
            result[category][field] = [value, round(top / total, 3)]
    return dict(result)


def train(limit):
    with gzip.open(TRAIN, "rt") as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda ep: int(ep["episode_id"]))
    labels = [(int(episode["episode_id"]), categories(episode)) for episode in episodes]
    vocabulary = {role: {target[i] for _, records in labels for target in records}
                  for i, role in enumerate(ROLES)}
    train_x, train_y, validation = ({r: [] for r in ROLES} for _ in range(3))
    counts = collections.Counter()
    for ep, records in labels:
        path = TRAIN_MEMORY / f"ep_{ep}/observations.jsonl"
        if not path.is_file():
            continue
        actions, facts = read_facts(path)
        anchors = detect_anchors(actions)
        if len(actions) != 96 or len(anchors) not in {2*len(records), 2*len(records)+1}:
            continue
        counts["episodes"] += 1
        held_out = ep % 7 == 0
        for (pick, place), truth in zip(zip(anchors[::2], anchors[1::2]), records, strict=True):
            for role, expected in zip(ROLES, truth, strict=True):
                names, vectors = make_candidates(facts, pick, place, role, vocabulary[role])
                if held_out:
                    validation[role].append((names, vectors, expected))
                else:
                    train_x[role].extend(vectors)
                    train_y[role].extend(name == expected for name in names)
        if counts["episodes"] >= limit:
            break
    bundle = {"source": "FindingDory train event categories + predicted Stage A RGB features",
              "episode_count": counts["episodes"], "roles": {},
              "attribute_priors": attribute_priors(episodes)}
    for role in ROLES:
        labels = np.asarray(train_y[role], dtype=bool)
        model = HistGradientBoostingClassifier(max_iter=100, max_leaf_nodes=16,
                                                min_samples_leaf=25, l2_regularization=1.)
        model.fit(np.asarray(train_x[role]), labels)
        held_out = []
        for names, vectors, expected in validation[role]:
            if not names:
                continue
            p = model.predict_proba(np.asarray(vectors))[:, 1]
            idx = int(np.argmax(p))
            held_out.append((float(p[idx]), names[idx] == expected))
        default = 0.65 if role != "object_category" else 0.50
        candidates = []
        for cutoff in (0.35, 0.45, 0.50, 0.55, 0.65, 0.75, 0.85):
            selected = [right for p, right in held_out if p >= cutoff]
            if len(selected) >= 20:
                precision = sum(selected) / len(selected)
                if precision >= (0.60 if role == "object_category" else 0.72):
                    candidates.append((cutoff, len(selected), precision))
        threshold, accepted, accuracy = min(candidates) if candidates else (default, 0, None)
        info = {"training_rows": len(labels), "training_positives": int(labels.sum()),
                "heldout_transfers": len(validation[role]), "threshold": threshold,
                "heldout_overrides": accepted, "heldout_precision": accuracy}
        print(role, json.dumps(info), flush=True)
        bundle["roles"][role] = {"model": model, "vocabulary": vocabulary[role], "audit": info}
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODEL)
    print(f"Saved {MODEL} using {bundle['episode_count']} train episodes", flush=True)


def apply(records, memory, output, second_view=None, rgb_dir=None):
    bundle = joblib.load(MODEL)
    rgb_heads = joblib.load(rgb_dir / "rgb_heads.joblib") if rgb_dir else {}
    output.mkdir(parents=True, exist_ok=True)
    all_episodes = []
    for record_file in records:
        data = json.loads(record_file.read_text())
        episode, = data["episodes"]
        source = memory / record_file.stem / "observations.jsonl"
        _, facts = read_facts(source)
        positions = visual_positions(source)
        episode["nav_goal_pos"] = last_view_position(positions)
        episode["nav_goal_pos_source"] = (
            "approximation_from_last_RGB_view" if episode["nav_goal_pos"] else None)
        vocabulary = set().union(*(item["vocabulary"] for item in bundle["roles"].values()))
        episode["visually_seen_categories"] = {
            name: sorted([[frame, round(float(depth), 3)] for frame, _, depth in entries],
                         key=lambda row: (row[1], row[0]))[:5]
            for name, entries in positions.items() if name in vocabulary}
        if second_view:
            other, = json.loads((second_view / record_file.name).read_text())["episodes"]
            other_events = {(event.get("pick_anchor"), event.get("place_anchor")): event
                            for event in other["events"]}
        else:
            other_events = {}
        rgb_features = joblib.load(rgb_dir / f"{record_file.stem}.joblib") if rgb_heads else {}
        instances = collections.defaultdict(list)
        for event in episode["events"]:
            pick, place = event.get("pick_anchor"), event.get("place_anchor")
            second = other_events.get((pick, place), {})
            event["visual_candidates"] = {}
            for role, group in bundle["roles"].items():
                names, vectors = make_candidates(facts, pick, place, role, group["vocabulary"])
                visual_label = normalize(event.get(role))
                second_label = normalize(second.get(role))
                if role == "object_category" and second_label:
                    event["unprompted_object_category"] = second_label
                    event[role] = second_label
                    if second_label != visual_label:
                        for attr in ("color", "shape", "material", "print_or_design", "functionality"):
                            event[attr] = second.get(attr)
                if not names:
                    continue
                probabilities = group["model"].predict_proba(np.asarray(vectors))[:, 1]
                ranked = sorted(zip(probabilities, names), reverse=True)
                event["visual_candidates"][role] = [
                    [name, round(float(probability), 4)] for probability, name in ranked[:4]]
                event[f"vlm_{role}"] = visual_label or None
                best, label = ranked[0]
                if best >= group["audit"]["threshold"] or not event.get(role):
                    event[role] = label
            if (vectors := rgb_features.get((pick, place))) is not None:
                for index, role in enumerate(ROLES):
                    head = rgb_heads[role]
                    probs = head["model"].predict_proba(np.asarray([vectors[index]], dtype=np.float32))[0]
                    rank = np.argsort(-probs)
                    best, label = float(probs[rank[0]]), str(head["model"].classes_[rank[0]])
                    event["rgb_" + role] = {"label": label, "confidence": round(best, 4)}
                    if best >= head["threshold"]:
                        event[role] = label
            category = normalize(event.get("object_category"))
            known = bundle.get("attribute_priors", {}).get(category, {})
            event["learned_attribute_priors"] = known
            for attr, (value, confidence) in known.items():
                if not event.get(attr) or (attr in {"shape", "material", "functionality"} and confidence >= .94):
                    event[attr] = value
            event["estimated_entities"] = {}
            event["estimated_positions"] = {}
            for role, anchor in zip(ROLES, (place, pick, place), strict=True):
                name = normalize(event.get(role))
                position = estimate_position(positions, name, anchor)
                if position is None:
                    continue
                namespace = ("object" if role == "object_category" else "receptacle", name)
                candidates = instances[namespace]
                index = next((i for i, point in enumerate(candidates)
                              if np.linalg.norm(np.asarray(point) - position) <= .55), None)
                if index is None:
                    index = len(candidates)
                    candidates.append(position)
                event["estimated_positions"][role] = position
                event["estimated_entities"][role] = f"{namespace[0]}_{name}_{index}"
        groups = ("candidate_objects", "candidate_start_receps", "candidate_goal_receps")
        for index, event in enumerate(episode["events"]):
            for key, group in zip(ROLES, groups, strict=True):
                episode[group][index]["object_category"] = event[key]
                episode[group][index]["position"] = event["estimated_positions"].get(key)
                episode[group][index]["position_source"] = (
                    "estimated_from_RGB" if key in event["estimated_positions"] else None)
        episode["source"]["category_calibration"] = bundle["source"]
        episode["source"]["uses_rgb_head"] = bool(rgb_heads)
        (output / record_file.name).write_text(json.dumps(data, ensure_ascii=False, indent=2))
        all_episodes.append(episode)
    (output / "episodes.json").write_text(json.dumps(
        {"format": "video_episode_record_v1", "episodes": all_episodes}, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--limit", type=int, default=700)
    apply_parser = sub.add_parser("apply")
    apply_parser.add_argument("--memory", required=True, type=Path)
    apply_parser.add_argument("--output", required=True, type=Path)
    apply_parser.add_argument("--second-view", type=Path)
    apply_parser.add_argument("--rgb-dir", type=Path)
    apply_parser.add_argument("records", type=Path, nargs="+")
    args = parser.parse_args()
    if args.action == "train":
        train(args.limit)
    else:
        apply(args.records, args.memory, args.output, args.second_view, args.rgb_dir)


if __name__ == "__main__":
    main()
