"""Link revisits of the same surface using verified RGB keypoint matches."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import gzip
import itertools
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
ACTIVE = {"snap_object", "desnap_object", "full_body_action", "manipulation_mode", "empty_action"}
PHASES = ("pick", "place")
ROLES = ("start_receptacle", "goal_receptacle")
VIDEO = ROOT / "data/findingdory-subsampled-96/videos/val"
TRAIN = ROOT / "data/findingdory-habitat/findingdory/train/episodes.json.gz"
MEMORY = ROOT / "data/stage_c_video_memory/train"


def frame_window(anchor):
    return [index for index in range(anchor - 1, anchor + 2) if 0 <= index < 96]


def anchor_frames(source):
    observations = []
    with source.open() as rows:
        for line in rows:
            row = json.loads(line)
            action = next((node["content"].get("action") for node in
                           (row.get("prediction") or {}).get("nodes", []) if node["type"] == "Event"), None)
            observations.append((row["clip_index"], action))
    result = []
    for is_active, group in itertools.groupby(observations, key=lambda row: row[1] in ACTIVE):
        if not is_active:
            continue
        frames = list(group)
        if all(action == "empty_action" for _, action in frames):
            continue
        marked = [index for index, action in frames if action in {"snap_object", "desnap_object"}]
        result.append(marked[0] if marked else frames[len(frames)//2][0])
    return result


def describe(orb, pixels):
    import cv2

    scaled = cv2.resize(pixels, (240, 320), interpolation=cv2.INTER_AREA)
    grey = cv2.cvtColor(scaled, cv2.COLOR_RGB2GRAY)
    mask = np.zeros_like(grey)
    mask[28:302, 9:231] = 255
    # Ignore the region frequently filled by the robot arm.
    mask[166:302, 93:154] = 0
    keys, desc = orb.detectAndCompute(grey, mask)
    return np.asarray([key.pt for key in keys], dtype=np.float32), desc


def pair_geometry(matcher, first, second):
    import cv2

    source, a = first
    target, b = second
    if a is None or b is None or len(a) < 6 or len(b) < 6:
        return [0.] * 5
    good = [duo[0] for duo in matcher.knnMatch(a, b, k=2) if len(duo) == 2
            and duo[0].distance < .77 * duo[1].distance]
    if len(good) < 6:
        return [len(good), 0., 0., 0., 0.]
    source_xy = source[[m.queryIdx for m in good]]
    target_xy = target[[m.trainIdx for m in good]]
    _, inliers = cv2.estimateAffinePartial2D(source_xy, target_xy, method=cv2.RANSAC,
                                           ransacReprojThreshold=4.0, maxIters=100)
    if inliers is None or int(inliers.sum()) < 3:
        return [len(good), 0., 0., 0., 0.]
    xy = source_xy[inliers.ravel().astype(bool)]
    spread = np.ptp(xy, axis=0)
    return [len(good), int(inliers.sum()), float(inliers.mean()),
            float(np.mean(xy[:, 1] >= 150)), float(spread[0] * spread[1] / (240 * 320))]


def features_for_surfaces(surfaces, frames, training, descriptor="orb"):
    import cv2

    if descriptor == "sift":
        detector = cv2.SIFT_create(nfeatures=400, contrastThreshold=.02)
        matcher = cv2.BFMatcher(cv2.NORM_L2)
    else:
        detector = cv2.ORB_create(nfeatures=360, fastThreshold=10)
        matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
    available = {index for _, _, anchor, _, _ in surfaces for index in frame_window(anchor)}
    descriptions = {index: describe(detector, frames(index)) for index in available}
    pairs = []
    for left, right in itertools.combinations(surfaces, 2):
        i, phase, anchor, label, identity = left
        j, second_phase, second_anchor, second_label, second_identity = right
        if label != second_label:
            continue
        geometry = np.asarray([pair_geometry(matcher, descriptions[a], descriptions[b])
                               for a, b in itertools.product(frame_window(anchor), frame_window(second_anchor))])
        ranking = np.argsort(geometry[:, 1])[::-1]
        top = geometry[ranking[:2]]
        values = [*top[0].tolist(), *top.mean(axis=0).tolist(),
                  abs(anchor - second_anchor) / 95, int(phase == second_phase)]
        pairs.append({"left": [i, phase], "right": [j, second_phase], "features": values})
        if training:
            pairs[-1]["same"] = identity == second_identity
    return pairs


def training_episode(episode, descriptor="orb"):
    import cv2

    clip = MEMORY / f"ep_{episode['episode_id']}"
    observations = clip / "observations.jsonl"
    if not observations.is_file():
        return None
    anchors = anchor_frames(observations)
    count = len(episode["targets"])
    if len(anchors) not in (2 * count, 2 * count + 1):
        return None
    label_maps = [{row["object_name"]: row["object_category"] for row in episode[field]}
                  for field in ("candidate_start_receps", "candidate_goal_receps")]
    surfaces = [(i, phase, anchors[2*i+p], label_maps[p][ref[p][0]], ref[p][0])
                for i, ref in enumerate(zip(episode["target_receptacles"], episode["goal_receptacles"], strict=True))
                for p, phase in enumerate(PHASES)]
    images = {index: clip / f"clip_{index:02d}.jpg" for _, _, anchor, _, _ in surfaces
              for index in frame_window(anchor)}
    if any(not path.is_file() for path in images.values()):
        return None
    pairs = features_for_surfaces(surfaces,
                                 lambda i: cv2.cvtColor(cv2.imread(str(images[i])), cv2.COLOR_BGR2RGB),
                                 True, descriptor)
    return {"scene": episode["scene_id"], "pairs": pairs}


def generated_episode(episode, descriptor="orb"):
    import av
    from submission3_video_metadata import canonical

    surfaces = [(i, phase, event[f"{phase}_anchor"], canonical(event[role]), None)
                for i, event in enumerate(episode["events"]) for phase, role in zip(PHASES, ROLES, strict=True)
                if event.get(f"{phase}_anchor") is not None and event.get(role)]
    indices = {index for _, _, anchor, _, _ in surfaces for index in frame_window(anchor)}
    with av.open(str(VIDEO / f"ep_{episode['episode_id']}.mp4")) as container:
        images = {i: frame.to_ndarray(format="rgb24") for i, frame in enumerate(container.decode(video=0))
                  if i in indices}
    pairs = features_for_surfaces(surfaces, images.__getitem__, False, descriptor)
    return {"episode": episode["episode_id"], "pairs": pairs}


def extract(output, records, descriptor):
    import cv2

    cv2.setNumThreads(1)
    if records:
        episodes = json.loads(records.read_text())["episodes"]
        worker = generated_episode
    else:
        with gzip.open(TRAIN, "rt") as stream:
            episodes = json.load(stream)["episodes"]
        worker = training_episode
    with ThreadPoolExecutor(max_workers=14) as pool, output.open("w") as handle:
        for i, row in enumerate(pool.map(partial(worker, descriptor=descriptor), episodes)):
            if row:
                handle.write(json.dumps(row) + "\n")
            if (i+1) % 25 == 0:
                print(f"Processed {i+1}/{len(episodes)} episodes", flush=True)


def fit_apply(training, evaluated, source, output, minimum_precision=.86, preserve_existing=False):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from submission3_video_metadata import atomic_json

    rows = [json.loads(line) for line in training.open()]
    scenes = {scene: i for i, scene in enumerate(sorted({row["scene"] for row in rows}))}
    train = [pair for row in rows if scenes[row["scene"]] % 5 for pair in row["pairs"]]
    validation = [pair for row in rows if scenes[row["scene"]] % 5 == 0 for pair in row["pairs"]]
    model = HistGradientBoostingClassifier(max_iter=160, max_leaf_nodes=12,
                                           min_samples_leaf=24, l2_regularization=1.0)
    model.fit([pair["features"] for pair in train], [pair["same"] for pair in train])
    scores = model.predict_proba([pair["features"] for pair in validation])[:, 1]
    actual = np.asarray([pair["same"] for pair in validation])
    print(f"Training pairs {len(train)}, heldout pairs {len(validation)}", flush=True)
    threshold = None
    for cutoff in (.65, .72, .80, .85, .90, .94, .97):
        mask = scores >= cutoff
        precision = float(actual[mask].mean()) if mask.any() else 0.
        print(f"cutoff={cutoff} accepted={int(mask.sum())} precision={precision:.3f}", flush=True)
        if threshold is None and mask.sum() >= 20 and precision >= minimum_precision:
            threshold = cutoff
    records = json.loads(source.read_text())
    if threshold is None:
        print("No validation-supported geometry threshold", flush=True)
        atomic_json(output, records)
        return
    by_episode = {row["episode"]: row["pairs"] for row in map(json.loads, evaluated.open())}
    changes = 0
    for episode in records["episodes"]:
        pairs = by_episode[episode["episode_id"]]
        if not pairs:
            continue
        scores = model.predict_proba([pair["features"] for pair in pairs])[:, 1]
        groups = {}
        if preserve_existing:
            originals = {}
            for index, event in enumerate(episode["events"]):
                for phase, role in zip(PHASES, ROLES, strict=True):
                    identity = event.get("estimated_entities", {}).get(role)
                    if identity:
                        key = (index, phase)
                        groups[key] = originals.setdefault(identity, key)
        touched = set()
        for pair, confidence in zip(pairs, scores, strict=True):
            if confidence < threshold:
                continue
            left, right = tuple(pair["left"]), tuple(pair["right"])
            old_left, old_right = groups.get(left, left), groups.get(right, right)
            if old_left == old_right:
                continue
            touched.discard(old_right)
            touched.add(old_left)
            for key, group in list(groups.items()):
                if group == old_right:
                    groups[key] = old_left
            groups[left] = groups[right] = old_left
            changes += 1
        for (index, phase), (first, anchor_phase) in groups.items():
            if (first, anchor_phase) not in touched:
                continue
            role = ROLES[PHASES.index(phase)]
            event = episode["events"][index]
            event.setdefault("estimated_entities", {})[role] = f"rgb_surface_{first}_{anchor_phase}"
        if touched:
            episode["source"]["surface_geometry"] = "RGB keypoint matches with train-only calibration"
    print(f"Linked {changes} repeated surfaces", flush=True)
    atomic_json(output, records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("extract", "fit-apply"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--train-pairs", type=Path)
    parser.add_argument("--eval-pairs", type=Path)
    parser.add_argument("--minimum-precision", type=float, default=.86)
    parser.add_argument("--descriptor", choices=("orb", "sift"), default="orb")
    parser.add_argument("--preserve-existing", action="store_true")
    args = parser.parse_args()
    if args.mode == "extract":
        extract(args.out, args.records, args.descriptor)
    else:
        fit_apply(args.train_pairs, args.eval_pairs, args.records, args.out, args.minimum_precision,
                  args.preserve_existing)
