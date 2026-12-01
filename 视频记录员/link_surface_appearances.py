"""Link repeated views of the same furniture using RGB appearance."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import itertools
import json
from pathlib import Path
import random

import joblib
import numpy as np
from PIL import Image
from sklearn.ensemble import HistGradientBoostingClassifier

from calibrate_visual_metadata import TRAIN, TRAIN_MEMORY, categories
from fit_rgb_labels import anchors
from generate import read_video
from read_with_trained_model import VIDEO
from submission3_video_metadata import atomic_json, canonical


def thumbnail(image):
    width, height = image.size
    box = (int(.05*width), int(.12*height), int(.95*width), int(.89*height))
    area = np.asarray(image.crop(box).resize((24, 26)), dtype=np.float32) / 255
    grey = area.mean(axis=2)
    rgb_hist = np.asarray([np.histogram(area[:, :, channel], bins=8, range=(0, 1))[0] / grey.size
                           for channel in range(3)], dtype=np.float32)
    return grey, rgb_hist, area


def compare(left, right):
    luma, color, pixels = left
    luma_b, color_b, pixels_b = right
    hamming = np.mean((luma[:, 1:] > luma[:, :-1]) != (luma_b[:, 1:] > luma_b[:, :-1]))
    centered = np.abs((luma-luma.mean()) - (luma_b-luma_b.mean())).mean()
    pixel_error = np.abs(pixels - pixels_b).mean()
    hist_error = np.abs(color-color_b).sum()
    return hamming, centered, pixel_error, hist_error


def vector(first, second):
    frame_a, phase_a, pictures_a = first
    frame_b, phase_b, pictures_b = second
    differences = np.asarray([compare(a,b) for a,b in itertools.product(pictures_a, pictures_b)])
    return np.concatenate((differences.min(axis=0), differences.mean(axis=0),
                           [abs(frame_a-frame_b)/95, int(phase_a==phase_b)]))


def image_indices(index):
    return sorted({max(0, min(95, index + d)) for d in (-2, -1, 0, 1, 2)})


def train_episode(episode):
    directory = TRAIN_MEMORY / f"ep_{episode['episode_id']}"
    memory = directory / "observations.jsonl"
    if not memory.is_file():
        return None
    labels = categories(episode)
    points = anchors(memory)
    if len(points) not in (2*len(labels), 2*len(labels)+1):
        return None
    selected = []
    supports = zip(episode["target_receptacles"], episode["goal_receptacles"], strict=True)
    for index, (label, names) in enumerate(zip(labels, supports, strict=True)):
        for phase in (0,1):
            frame = points[2*index+phase]
            selected.append((label[phase+1], names[phase][0], frame, phase))
    needed = {index for _, _, frame, _ in selected for index in image_indices(frame)}
    photos = {}
    for index in needed:
        path = directory / f"clip_{index:02d}.jpg"
        if not path.is_file():
            return None
        with Image.open(path) as image:
            photos[index] = thumbnail(image.convert("RGB"))
    rows = [(name, identity, (frame, phase, [photos[index] for index in image_indices(frame)]))
            for name, identity, frame, phase in selected]
    pairs = [(vector(a[2],b[2]), a[1]==b[1]) for a,b in itertools.combinations(rows,2) if a[0]==b[0]]
    return (episode["scene_id"], pairs) if pairs else None


def fit(destination, limit):
    with gzip.open(TRAIN, "rt") as handle:
        source = json.load(handle)["episodes"]
    random.Random(302).shuffle(source)
    with ThreadPoolExecutor(max_workers=10) as pool:
        examples = [result for result in pool.map(train_episode, source[:limit]) if result]
    scenes = {key: i for i,key in enumerate(sorted({scene for scene,_ in examples}))}
    train = [pair for scene,pairs in examples if scenes[scene]%6 for pair in pairs]
    dev = [pair for scene,pairs in examples if not scenes[scene]%6 for pair in pairs]
    x,y = zip(*train)
    vx,vy = zip(*dev)
    model = HistGradientBoostingClassifier(learning_rate=.08, max_iter=150, max_leaf_nodes=12,
                                         min_samples_leaf=20, l2_regularization=1.2)
    model.fit(x,y)
    scores = model.predict_proba(vx)[:,1]
    good = np.asarray(vy)
    eligible = [(cut, int(keep.sum()), float(good[keep].mean())) for cut in (.5,.6,.7,.8,.9,.95)
                if (keep := scores>=cut).sum() >= 20 and good[keep].mean() >= .80]
    threshold, count, precision = eligible[0] if eligible else (1., 0, None)
    joblib.dump({"model":model, "threshold":threshold}, destination)
    print(f"Train pairs {len(train)}, heldout {len(dev)}, threshold {threshold}, "
          f"heldout accepted {count}, precision {precision}", flush=True)


def apply(source, model_path, output):
    payload = json.loads(source.read_text())
    fitted = joblib.load(model_path)
    pairs_merged = 0
    if fitted["threshold"] >= 1.:
        atomic_json(output,payload)
        return
    for record in payload["episodes"]:
        _, images = read_video(VIDEO/f"ep_{record['episode_id']}.mp4",96)
        cache = {index:thumbnail(image) for index,image in images.items()}
        surfaces = []
        for event in record["events"]:
            for phase,(role, frame_name) in enumerate((("start_receptacle","pick_anchor"),
                                                       ("goal_receptacle","place_anchor"))):
                index = event.get(frame_name)
                label = canonical(event.get(role))
                if index is not None and label:
                    clip = (index, phase, [cache[i] for i in image_indices(index)])
                    surfaces.append((event,role,label,clip))
        groups = list(range(len(surfaces)))
        for left,right in itertools.combinations(range(len(surfaces)),2):
            a,b = surfaces[left],surfaces[right]
            if a[2]!=b[2]:
                continue
            v = vector(a[3],b[3])
            probability = fitted["model"].predict_proba([v])[0,1]
            if probability >= fitted["threshold"] and groups[left] != groups[right]:
                old = groups[right]
                groups = [groups[left] if group==old else group for group in groups]
                pairs_merged += 1
        instances = {}
        for group,(event,role,label,_) in zip(groups,surfaces,strict=True):
            instances.setdefault(group,[]).append((event,role,label))
        for group,items in instances.items():
            if len(items) >= 2:
                for event,role,label in items:
                    event.setdefault("estimated_entities",{})[role] = f"visual_surface_{label}_{group}"
        record["source"]["rgb_surface_linker"] = True
    atomic_json(output,payload)
    print(f"Merged {pairs_merged} surface pairs",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("fit","apply"))
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--records",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--limit",type=int,default=1000)
    args=parser.parse_args()
    if args.mode=="fit":
        fit(args.model,args.limit)
    elif args.records and args.out:
        apply(args.records,args.model,args.out)
    else:
        parser.error("apply requires --records and --out")
