"""Learn three event labels directly from frozen visual features of train videos."""

import argparse
import collections
import gzip
import json
import os
from pathlib import Path

import av
import joblib
import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from calibrate_visual_metadata import ROLES, TRAIN, TRAIN_MEMORY, categories

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = PROJECT / "data/findingdory-subsampled-96/videos"
MODEL = PROJECT / "models/Qwen2.5-VL-3B-Instruct"
EVAL_MEMORY = PROJECT / "data/answer_evalset_3100_plus1000/original_video_memory/validation"
OUT = ROOT / "输出/RGB识别"
ACTIVE = {"snap_object", "desnap_object", "full_body_action", "manipulation_mode", "empty_action"}


def anchors(path):
    observations = [json.loads(line) for line in path.open()]
    groups, active = [], []
    for row in observations:
        index = row["clip_index"]
        event = next((node["content"] for node in (row.get("prediction") or {}).get("nodes", [])
                      if node.get("type") == "Event"), {})
        action = event.get("action")
        if action in ACTIVE:
            active.append((index, action))
        elif active:
            groups.append(active)
            active = []
    if active:
        groups.append(active)
    result = []
    for group in groups:
        if all(action == "empty_action" for _, action in group):
            continue
        explicit = [index for index, action in group if action in {"snap_object", "desnap_object"}]
        result.append(explicit[0] if explicit else group[len(group)//2][0])
    return result


def load_sample(frames, anchor):
    offsets = [-1, 0, 1] if anchor is not None else []
    if not offsets:
        return None
    selected = [frames[min(95, max(0, anchor+delta))] for delta in offsets]
    photos = []
    for img in selected:
        w, h = img.size
        photos.extend([img, img.crop((round(w*.22), round(h*.42),
                                      round(w*.82), round(h*.93)))])
    return photos


class Encoder:
    def __init__(self):
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        self.encoder = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.bfloat16,
            device_map={"": "cuda:0"}, attn_implementation="sdpa").eval().model

    @torch.inference_mode()
    def features(self, images):
        data = self.processor.image_processor(images=images, return_tensors="pt",
                                              min_pixels=112**2, max_pixels=224**2).to("cuda:0")
        outputs = self.encoder.get_image_features(data["pixel_values"], data["image_grid_thw"])
        return torch.stack([feature.float().mean(0) for feature in outputs.pooler_output]).cpu().numpy()

    def encode(self, frames, spans):
        job = []
        for index, (pick, place) in enumerate(spans):
            for phase, anchor in enumerate((pick, place)):
                views = load_sample(frames, anchor)
                if views is not None:
                    job.append((index, phase, views))
        pieces = collections.defaultdict(dict)
        for start in range(0, len(job), 12):
            batch = job[start:start+12]
            images = [image for _, _, views in batch for image in views]
            encoded = self.features(images).reshape(len(batch), 3, 2, -1)
            for (index, phase, _), windows in zip(batch, encoded, strict=True):
                full, crop = windows.mean(axis=0)
                pieces[index][phase] = np.stack((full, crop))
        records = []
        for index in range(len(spans)):
            begin, end = pieces[index].get(0), pieces[index].get(1)
            if begin is None or end is None:
                records.append(None)
            else:
                records.append([np.concatenate((begin[1], end[1])),
                                begin.flatten(), end.flatten()])
        return records


def frames(path):
    with av.open(str(path)) as container:
        images = [frame.to_image() for frame in container.decode(video=0)]
    if len(images) != 96:
        raise ValueError(f"Expected 96 frames: {path}")
    return images


def extract(args):
    with gzip.open(TRAIN, "rt") as handle:
        episodes = sorted(json.load(handle)["episodes"], key=lambda row: int(row["episode_id"]))
    episodes = [ep for ep in episodes if int(ep["episode_id"]) % args.shards == args.shard]
    encoder = Encoder()
    training = []
    out = OUT / f"train_shard_{args.shard}.joblib"
    OUT.mkdir(parents=True, exist_ok=True)
    count = 0
    for ep in episodes:
        episode = f"ep_{ep['episode_id']}"
        video = DATA / "train" / f"{episode}.mp4"
        memory = TRAIN_MEMORY / episode / "observations.jsonl"
        if not video.is_file() or not memory.is_file():
            continue
        ordered = categories(ep)
        spans = anchors(memory)
        if len(spans) not in {2*len(ordered), 2*len(ordered)+1}:
            continue
        pairs = list(zip(spans[::2], spans[1::2]))
        embeddings = encoder.encode(frames(video), pairs)
        training.extend((int(ep["episode_id"]), label, np.asarray(vectors, dtype=np.float16))
                        for label, vectors in zip(ordered, embeddings, strict=True)
                        if vectors is not None)
        count += 1
        if count % 20 == 0:
            print(f"Shard {args.shard}: {count} train episodes, {len(training)} transfers", flush=True)
        if count >= args.limit:
            break
    joblib.dump(training, out)
    print(f"Saved {out}: {count} train episodes, {len(training)} transfers", flush=True)
    return encoder


def encode_eval(args, encoder=None):
    encoder = encoder or Encoder()
    for episode_id in args.episodes:
        if episode_id % args.shards != args.shard:
            continue
        episode = f"ep_{episode_id}"
        video = DATA / "val" / f"{episode}.mp4"
        memory = args.eval_memory / episode / "observations.jsonl"
        spans = anchors(memory)
        pairs = list(zip(spans[::2], spans[1::2]))
        result = encoder.encode(frames(video), pairs)
        joblib.dump(dict(zip(pairs, result, strict=True)), args.eval_output / f"{episode}.joblib")
        print(f"Saved {episode}: {len(pairs)} visual features", flush=True)


def fit(args):
    rows = [row for path in sorted(OUT.glob("train_shard_*.joblib")) for row in joblib.load(path)]
    if len(rows) < 50:
        raise ValueError("Too few train examples")
    train = [row for row in rows if row[0] % 11 != 0]
    dev = [row for row in rows if row[0] % 11 == 0]
    models = {}
    for role_idx, role in enumerate(ROLES):
        x = np.asarray([row[2][role_idx] for row in train], dtype=np.float32)
        y = [row[1][role_idx] for row in train]
        x_dev = np.asarray([row[2][role_idx] for row in dev], dtype=np.float32)
        y_dev = np.asarray([row[1][role_idx] for row in dev])
        model = make_pipeline(Normalizer(), PCA(n_components=min(128, len(x)-1), random_state=8),
                              LogisticRegression(C=25, max_iter=300))
        model.fit(x, y)
        p = model.predict_proba(x_dev)
        outcomes = model.classes_[np.argmax(p, axis=1)] == y_dev
        confidence = p.max(axis=1)
        choices = []
        for threshold in (.35, .45, .55, .65, .75, .85, .90):
            keep = confidence >= threshold
            if keep.sum() >= 15 and outcomes[keep].mean() >= .73:
                choices.append(threshold)
        threshold = min(choices) if choices else 1.
        models[role] = {"model": model, "threshold": threshold}
        print(role, f"train={len(train)} dev={len(dev)} accuracy={outcomes.mean():.3f} "
                    f"threshold={threshold}", flush=True)
    joblib.dump(models, OUT / "rgb_heads.joblib")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["extract", "encode-eval", "fit"])
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=3)
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--episodes", nargs="+", type=int, default=[4, 16, 28, 40, 52, 64, 76, 88])
    parser.add_argument("--eval-output", type=Path, default=OUT)
    parser.add_argument("--eval-memory", type=Path, default=EVAL_MEMORY)
    args = parser.parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    if args.action == "extract":
        encoder = extract(args)
        args.eval_output.mkdir(parents=True, exist_ok=True)
        encode_eval(args, encoder)
    elif args.action == "encode-eval":
        args.eval_output.mkdir(parents=True, exist_ok=True)
        encode_eval(args)
    else:
        fit(args)


if __name__ == "__main__":
    main()
