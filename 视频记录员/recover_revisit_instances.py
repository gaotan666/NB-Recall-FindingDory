"""Fuse visual and positional evidence to deduplicate furniture visits."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import itertools
import json
from pathlib import Path
import random

import numpy as np

from calibrate_visual_metadata import estimate_position, normalize, visual_positions
from link_surface_appearances import thumbnail, vector
from submission3_video_metadata import ARCHIVE, atomic_json, canonical, graph_from_record, question_index
from surface_instance_geometry import (MEMORY, PHASES, ROLES, TRAIN, VIDEO, anchor_frames,
                                       describe, frame_window, pair_geometry)

REVISIT_TASKS = {52, 53, 54, 55, 57}
VIDEO_MEMORY = ARCHIVE / "data/stage_c_video_memory/validation"
SIMILAR_FURNITURE = ({"cabinet", "chest_of_drawers"}, {"table", "desk", "counter"}, {"chair", "stool"})


def position_features(left, right):
    if left is None or right is None:
        return [3., 2., 0.]
    dx, dy, dz = np.abs(np.asarray(left) - right)
    return [min(3., float(np.hypot(dx, dz))), min(2., float(dy)), 1.]


def extract_features(visits, pictures, identities=None):
    import cv2

    detector = cv2.ORB_create(nfeatures=230, fastThreshold=10)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    descriptors = {frame: describe(detector, np.asarray(image)) for frame, image in pictures.items()}
    previews = {frame: thumbnail(image) for frame, image in pictures.items()}
    geometry_cache = {}
    result = []
    image_windows = [[i for i in frame_window(frame) if i in pictures] for _, _, frame, _ in visits]
    for left, right in itertools.combinations(range(len(visits)), 2):
        _, first_phase, first, first_pos = visits[left]
        _, second_phase, second, second_pos = visits[right]
        a, b = image_windows[left], image_windows[right]
        if not a or not b:
            continue
        geometry = []
        for x, y in itertools.product(a, b):
            key = (x, y)
            if key not in geometry_cache:
                geometry_cache[key] = pair_geometry(matcher, descriptors[x], descriptors[y])
            geometry.append(geometry_cache[key])
        top = sorted(geometry, key=lambda row: row[1], reverse=True)[:2]
        appearance = vector((first, first_phase, [previews[i] for i in a]),
                            (second, second_phase, [previews[i] for i in b]))
        item = {"left": left, "right": right,
                "features": [*top[0], *np.mean(top, axis=0).tolist(), *appearance.tolist(),
                             *position_features(first_pos, second_pos)]}
        if identities is not None:
            item["same"] = identities[left] == identities[right]
        result.append(item)
    return result


def observe_tracks(source):
    facts = defaultdict(list)
    with source.open() as stream:
        for row in map(json.loads, stream):
            current = row.get("prediction") or {}
            supports = {edge.get("source"): edge.get("target") for edge in current.get("edges", [])
                        if edge.get("type") == "supports"}
            for node in current.get("nodes", []):
                if node.get("type") != "Fact":
                    continue
                value = node.get("content") or {}
                scope = (node.get("support") or {}).get("scope") or {}
                identity = supports.get(node.get("id")) or scope.get("entity")
                name = normalize(value.get("category"))
                depth = value.get("depth_m")
                box = value.get("bbox_xyxy_1000")
                pos = value.get("estimated_position")
                if (not isinstance(identity, str) or ":receptacle:" not in identity or not name
                        or not isinstance(depth, (int, float)) or not .15 <= depth <= 2.5
                        or not isinstance(box, list) or len(box) != 4
                        or not all(isinstance(x, (int, float)) for x in box)):
                    continue
                if not isinstance(pos, list) or len(pos) != 3 or not all(isinstance(x, (int, float)) for x in pos):
                    pos = None
                facts[name].append((row["clip_index"], identity.removeprefix("entity:"), depth, box, pos))
    return facts


def track_candidates(facts, label, frame, position):
    candidates = defaultdict(dict)
    for time, identity, depth, box, observed in facts.get(label, ()):
        delta = abs(frame-time)
        if delta > 3:
            continue
        if position is not None and isinstance(observed, list) and len(observed) == 3:
            if np.linalg.norm(np.asarray(position) - observed) > .65:
                continue
        x1, y1, x2, y2 = box
        horizontal = 1. if x1 <= 500 <= x2 else .45
        view = (1. if y2 >= 620 else .6) * horizontal
        score = view / ((1 + .35*delta) * (.6 + depth))
        candidates[identity][time] = max(score, candidates[identity].get(time, 0.))
    return {identity: sum(scores.values()) for identity, scores in candidates.items()}


def tracks_for_visits(source, visits, labels, identities=None):
    facts = observe_tracks(source)
    candidates = [track_candidates(facts, name, frame, pos)
                  for (_, _, frame, pos), name in zip(visits, labels, strict=True)]
    result = []
    for left, right in itertools.combinations(range(len(visits)), 2):
        a, b = candidates[left], candidates[right]
        top_a, top_b = max(a, key=a.get) if a else None, max(b, key=b.get) if b else None
        common = a.keys() & b.keys()
        weights = [min(a[key]/sum(a.values()), b[key]/sum(b.values())) for key in common]
        strongest = max((min(a[key], b[key]) for key in common), default=0.)
        imin = min(a.get(top_a, 0.), b.get(top_b, 0.))
        item = {"left": left, "right": right, "features": [len(a), len(b), len(common), imin,
                int(bool(top_a) and top_a == top_b), strongest, max(weights, default=0.),
                sum(weights), abs(visits[left][2]-visits[right][2])/95.]}
        if identities is not None:
            item["same"] = identities[left] == identities[right]
        result.append(item)
    return result


def train_episode(episode, only_tracks=False):
    from PIL import Image

    folder = MEMORY / f"ep_{episode['episode_id']}"
    source = folder / "observations.jsonl"
    if not source.is_file():
        return None
    anchors = anchor_frames(source)
    count = len(episode["targets"])
    if len(anchors) not in {2*count, 2*count+1}:
        return None
    classes = [{obj["object_name"]: obj["object_category"] for obj in episode[field]}
               for field in ("candidate_start_receps", "candidate_goal_receps")]
    positions = visual_positions(source)
    visits, identities, names = [], [], []
    for i, (first, second) in enumerate(zip(episode["target_receptacles"], episode["goal_receptacles"], strict=True)):
        for phase, name in enumerate((first[0], second[0])):
            frame = anchors[2*i+phase]
            label = normalize(classes[phase][name])
            visits.append((i, phase, frame, estimate_position(positions, label, frame)))
            identities.append(name)
            names.append(label)
    needed = {index for _, _, frame, _ in visits for index in frame_window(frame)}
    files = {index: folder / f"clip_{index:02d}.jpg" for index in needed}
    if any(not path.is_file() for path in files.values()):
        return None
    if only_tracks:
        return {"scene": episode["scene_id"], "pairs": tracks_for_visits(source, visits, names, identities)}
    pictures = {}
    for index, path in files.items():
        with Image.open(path) as image:
            pictures[index] = image.convert("RGB")
    return {"scene": episode["scene_id"], "pairs": extract_features(visits, pictures, identities)}


def video_episode(episode, only_tracks=False):
    import av

    graph = graph_from_record(episode, use_evidence=True)
    visits, reference = [], []
    memory = VIDEO_MEMORY / f"ep_{episode['episode_id']}" / "observations.jsonl"
    positions = visual_positions(memory)
    for index, event in enumerate(episode["events"]):
        for phase, (action, role, runs) in enumerate(zip(PHASES, ROLES, (graph.picks, graph.places), strict=True)):
            if not runs[index] or not event.get(role):
                continue
            frame = runs[index]["frame"]
            observed = estimate_position(positions, normalize(event[role]), frame)
            visits.append((index, phase, frame, observed))
            reference.append({"frame": frame, "phase": action, "category": event[role],
                              "identity": event.get("estimated_entities", {}).get(role)})
    if only_tracks:
        labels = [normalize(row["category"]) for row in reference]
        return {"episode": episode["episode_id"], "visits": reference, "pairs": tracks_for_visits(memory, visits, labels)}
    needed = {index for _, _, frame, _ in visits for index in frame_window(frame)}
    with av.open(str(VIDEO / f"ep_{episode['episode_id']}.mp4")) as source:
        pictures = {index: frame.to_image() for index, frame in enumerate(source.decode(video=0)) if index in needed}
    return {"episode": episode["episode_id"], "visits": reference, "pairs": extract_features(visits, pictures)}


def extract(path, records=None, limit=720, only_tracks=False):
    if not only_tracks:
        import cv2

        cv2.setNumThreads(1)
    if records:
        episodes = json.loads(records.read_text())["episodes"]
        extract_episode = video_episode
    else:
        with gzip.open(TRAIN, "rt") as stream:
            episodes = json.load(stream)["episodes"]
        random.Random(720).shuffle(episodes)
        episodes = episodes[:limit]
        extract_episode = train_episode
    with ThreadPoolExecutor(max_workers=16) as pool, path.open("w") as output:
        for index, row in enumerate(pool.map(partial(extract_episode, only_tracks=only_tracks), episodes), 1):
            if row:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            if index % 50 == 0:
                print(f"Processed {index}/{len(episodes)} videos", flush=True)


def read_jsonl(path):
    with path.open() as stream:
        return list(map(json.loads, stream))


def add_track_features(geometry, tracks):
    for area, identity in zip(geometry, tracks, strict=True):
        if (area.get("scene"), area.get("episode"), area.get("visits")) != (
                identity.get("scene"), identity.get("episode"), identity.get("visits")):
            raise ValueError("The visual and memory feature sets refer to different observations")
        for a, b in zip(area["pairs"], identity["pairs"], strict=True):
            if any(a.get(key) != b.get(key) for key in ("left", "right", "same")):
                raise ValueError("The visual and memory pair indexes are misaligned")
            a["features"].extend(b["features"])


def fit(training, evaluated, output, positive_weight, train_tracks=None, eval_tracks=None):
    from sklearn.ensemble import HistGradientBoostingClassifier

    rows = read_jsonl(training)
    episodes = read_jsonl(evaluated)
    if train_tracks and eval_tracks:
        add_track_features(rows, read_jsonl(train_tracks))
        add_track_features(episodes, read_jsonl(eval_tracks))
    scenes = {scene: i for i, scene in enumerate(sorted({row["scene"] for row in rows}))}
    fit_rows, heldout = [], []
    for row in rows:
        split = fit_rows if scenes[row["scene"]] % 5 else heldout
        split.extend(row["pairs"])
    model = HistGradientBoostingClassifier(max_iter=180, learning_rate=.08, max_leaf_nodes=16,
                                           min_samples_leaf=24, l2_regularization=1.5)
    targets = np.asarray([row["same"] for row in fit_rows], dtype=bool)
    model.fit([row["features"] for row in fit_rows], targets,
              sample_weight=np.where(targets, positive_weight, 1.))
    confidence = model.predict_proba([row["features"] for row in heldout])[:, 1]
    truth = np.asarray([row["same"] for row in heldout], dtype=bool)
    grade = []
    for threshold in (.30, .40, .50, .60, .70, .80, .85, .90, .93, .95, .97, .98, .99):
        mask = confidence >= threshold
        accepted, correct = int(mask.sum()), int(truth[mask].sum())
        grade.append({"threshold": threshold, "accepted": accepted, "correct": correct,
                      "precision": correct / accepted if accepted else 0.})
    for episode in episodes:
        pairs = episode["pairs"]
        if not pairs:
            continue
        scores = model.predict_proba([item["features"] for item in pairs])[:, 1]
        episode["pairs"] = [{"left": pair["left"], "right": pair["right"], "confidence": float(score)}
                            for pair, score in zip(pairs, scores, strict=True)]
    atomic_json(output, {"training_pairs": len(fit_rows), "positive_weight": positive_weight,
                         "heldout_pairs": len(heldout),
                         "heldout_same": int(truth.sum()), "calibration": grade, "episodes": episodes})
    print(json.dumps(grade, ensure_ascii=False), flush=True)


def compatible_furniture(left, right):
    a, b = canonical(left["category"]), canonical(right["category"])
    return a == b or any({a, b} <= family for family in SIMILAR_FURNITURE)


def deduplicate(frames, frame_to_visit, links, threshold, allow_identity, metadata, check_labels):
    representatives = []
    for frame in frames:
        current = frame_to_visit.get(frame)
        if current is None:
            representatives.append([frame])
            continue
        for group in representatives:
            duplicates = []
            for item in group:
                other = frame_to_visit.get(item)
                if other is None:
                    break
                identity = metadata[current]["identity"]
                old_match = bool(identity) and metadata[other]["identity"] == identity
                score = links.get(tuple(sorted((current, other))), 0.)
                compatible = not check_labels or compatible_furniture(metadata[current], metadata[other])
                duplicates.append((score >= threshold and compatible) or (allow_identity and old_match))
            if len(duplicates) == len(group) and all(duplicates):
                group.append(frame)
                break
        else:
            representatives.append([frame])
    return [group[0] for group in representatives]


def recover(args):
    old = json.loads(args.baseline.read_text())
    evidence = json.loads(args.evidence.read_text())
    thresholds = [row["threshold"] for row in evidence["calibration"]
                  if row["accepted"] >= args.minimum_pairs and row["precision"] >= args.minimum_precision]
    if not thresholds:
        print("No matching threshold passed the train-scene check", flush=True)
        atomic_json(args.out, old)
        return
    threshold = min(thresholds)
    episodes = {f"ep_{ep['episode']}": ep for ep in evidence["episodes"]}
    links = {name: {(item["left"], item["right"]): item["confidence"] for item in ep["pairs"]}
             for name, ep in episodes.items()}
    tasks = question_index()
    updated = old.copy()
    candidates, removed = 0, 0
    for key, prior in old.items():
        if prior["original_branch"] != "event_graph_decoder" or len(prior["frames"]) < 2:
            continue
        row = tasks[key]
        task = int(row["task_id"].split("_")[1])
        if task not in REVISIT_TASKS or -1 in prior["frames"]:
            continue
        name = row["ep_id"]
        visits = episodes[name]["visits"]
        phase = "pick" if task in {52, 55} else "place" if task in {53, 54} else None
        choices = {item["frame"]: i for i, item in enumerate(visits) if phase is None or phase == item["phase"]}
        frames = deduplicate(prior["frames"], choices, links[name], threshold, args.allow_identity, visits,
                             args.check_labels)
        if frames == prior["frames"]:
            continue
        candidates += 1
        removed += len(prior["frames"]) - len(frames)
        updated[key] = {**prior, "frames": frames, "rule": "same_furniture_video_match"}
    atomic_json(args.out, updated)
    print(f"threshold={threshold}, questions={candidates}, removed_frames={removed}", flush=True)


def combine(baseline, candidates, output, prefer_first=False):
    previous = json.loads(baseline.read_text())
    trials = [json.loads(path.read_text()) for path in candidates]
    if any(trial.keys() != previous.keys() for trial in trials):
        raise ValueError("All candidates must cover the same questions")
    result = previous.copy()
    for key, prior in previous.items():
        alternatives = [trial[key] for trial in trials if trial[key]["frames"] != prior["frames"]]
        for alternative in alternatives:
            if (prior["original_branch"] != "event_graph_decoder"
                    or alternative["rule"] != "same_furniture_video_match"
                    or not 0 < len(alternative["frames"]) < len(prior["frames"])
                    or not set(alternative["frames"]) <= set(prior["frames"])):
                raise ValueError("A candidate changes more than duplicate visits")
        if alternatives and (prefer_first or all(row["frames"] == alternatives[0]["frames"] for row in alternatives)):
            result[key] = alternatives[0]
    atomic_json(output, result)
    print(f"Combined {len(trials)} records, changed {sum(result[k] != v for k, v in previous.items())} questions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extract", "fit", "recover", "combine"))
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--training", type=Path)
    parser.add_argument("--evaluated", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--evidence", type=Path)
    parser.add_argument("--candidates", type=Path, nargs="+")
    parser.add_argument("--limit", type=int, default=720)
    parser.add_argument("--minimum-precision", type=float, default=.98)
    parser.add_argument("--minimum-pairs", type=int, default=12)
    parser.add_argument("--positive-weight", type=float, default=1.)
    parser.add_argument("--only-tracks", action="store_true")
    parser.add_argument("--train-tracks", type=Path)
    parser.add_argument("--eval-tracks", type=Path)
    parser.add_argument("--allow-identity", action="store_true")
    parser.add_argument("--check-labels", action="store_true")
    parser.add_argument("--prefer-first", action="store_true")
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args.out, args.records, args.limit, args.only_tracks)
    elif args.mode == "fit" and args.training and args.evaluated:
        if args.positive_weight <= 0:
            parser.error("The training weight must be positive")
        if bool(args.train_tracks) != bool(args.eval_tracks):
            parser.error("Supply both memory feature files")
        fit(args.training, args.evaluated, args.out, args.positive_weight,
            args.train_tracks, args.eval_tracks)
    elif args.mode == "recover" and args.baseline and args.evidence:
        recover(args)
    elif args.mode == "combine" and args.baseline and args.candidates:
        combine(args.baseline, args.candidates, args.out, args.prefer_first)
    else:
        parser.error("Supply the input paths for the requested operation")
