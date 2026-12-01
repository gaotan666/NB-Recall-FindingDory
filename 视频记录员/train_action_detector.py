"""Detect manipulation views from RGB, supervised only by FindingDory train replays."""

import argparse
import concurrent.futures
import itertools
import json
import random
from pathlib import Path

import av
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
REPLAYS = PROJECT / "data/sim_replay/train"
VIDEOS = PROJECT / "data/findingdory-subsampled-96/videos/val"
TARGET = ROOT / "输出/RGB识别/action_detector.pt"
PHASE_TARGET = TARGET.with_name("action_phase_detector.pt")


class ActionDetector(nn.Module):
    def __init__(self, classes=1):
        super().__init__()
        layers = []
        channels = 3
        for width in (24, 48, 96, 128):
            layers.extend([nn.Conv2d(channels, width, 3, padding=1), nn.BatchNorm2d(width),
                           nn.SiLU(), nn.MaxPool2d(2)])
            channels = width
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(),
                                 nn.Dropout(.15), nn.Linear(128 * 9, classes))

    def forward(self, images):
        return self.net(images).squeeze(1)


def image_array(picture):
    width, height = picture.size
    area = picture.convert("RGB").crop((0, round(height * .16), width, height))
    return np.asarray(area.resize((96, 96), Image.Resampling.BILINEAR), dtype=np.uint8)


def sample_episode(path):
    ep = int(path.name.removeprefix("ep_"))
    labels = [[], []]
    with (path / "observed.jsonl").open() as handle:
        for line in handle:
            row = json.loads(line)
            if not row.get("collection_phase") or not row.get("frame_ref") or (
                    "manipulation_mode" not in row):
                continue
            rgb = path / row["frame_ref"]
            if rgb.is_file():
                labels[bool(row["manipulation_mode"])].append(rgb)
    rng = random.Random(ep)
    result = []
    if not all(labels):
        return result
    for label, images in enumerate(labels):
        keep = rng.sample(images, min(len(images), 18))
        for image in keep:
            with Image.open(image) as picture:
                result.append((image_array(picture), label, ep))
    return result


def sample_phases(path):
    ep = int(path.name[3:])
    with (path / "observed.jsonl").open() as handle:
        rows = [row for row in map(json.loads, handle)
                if row.get("collection_phase") and row.get("frame_ref")]
    photos = []
    for moving, stream in itertools.groupby(rows, key=lambda row: row.get("manipulation_mode")):
        block = list(stream)
        names = {row.get("oracle_action_name") for row in block}
        phase = 1 if moving and "snap_object" in names else 2 if moving and "desnap_object" in names else 0
        count = min(12 if phase else 3, len(block))
        for index in np.linspace(0, len(block)-1, count, dtype=int):
            image = path / block[index]["frame_ref"]
            if image.is_file():
                with Image.open(image) as picture:
                    photos.append((image_array(picture), phase, ep))
    return photos


def batches(images, labels, batch=128, shuffle=False):
    array = torch.from_numpy(np.stack(images)).permute(0, 3, 1, 2)
    label = torch.as_tensor(labels, dtype=torch.float32)
    return DataLoader(TensorDataset(array, label), batch_size=batch, shuffle=shuffle,
                      pin_memory=True, num_workers=0)


def train(limit):
    random.seed(921)
    torch.manual_seed(921)
    selected = sorted(path for path in REPLAYS.glob("ep_*") if int(path.name[3:]) >= 160
                      and (path / "summary.json").is_file() and (path / "observed.jsonl").is_file())
    selected = sorted(random.sample(selected, min(limit, len(selected))))
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        examples = list(itertools.chain.from_iterable(pool.map(sample_episode, selected)))
    train_rows = [(pixels, label) for pixels, label, ep in examples if ep % 7 != 0]
    dev_rows = [(pixels, label) for pixels, label, ep in examples if ep % 7 == 0]
    train_images, train_labels = zip(*train_rows)
    dev_images, dev_labels = zip(*dev_rows)
    x_train = batches(train_images, train_labels, shuffle=True)
    x_dev = batches(dev_images, dev_labels, batch=256)
    model = ActionDetector().cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.002)
    criterion = nn.BCEWithLogitsLoss()
    print(f"Training {len(train_rows)} images, heldout {len(dev_rows)} images", flush=True)
    best = -1
    for epoch in range(10):
        model.train()
        for image, target in x_train:
            image = image.cuda(non_blocking=True).float().div_(255)
            target = target.cuda(non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = criterion(model(image), target)
            loss.backward()
            optimizer.step()
        model.eval()
        output, truth = [], []
        with torch.inference_mode():
            for image, target in x_dev:
                output.extend(model(image.cuda().float() / 255).sigmoid().cpu().tolist())
                truth.extend(target.tolist())
        valid, expected = np.asarray(output), np.asarray(truth, dtype=bool)
        threshold, quality = max(((cutoff, ((valid >= cutoff)[expected].mean() +
                                           (valid < cutoff)[~expected].mean()) / 2)
                                  for cutoff in (.35, .45, .55, .65, .75)), key=lambda item: item[1])
        print(f"epoch={epoch+1} balanced_accuracy={quality:.4f} threshold={threshold}", flush=True)
        if quality > best:
            TARGET.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"weights": model.state_dict(), "threshold": threshold,
                        "balanced_accuracy_train_holdout": float(quality)}, TARGET)
            best = quality


def train_phases(limit, epochs):
    rng = random.Random(184)
    torch.manual_seed(184)
    episodes = sorted(path for path in REPLAYS.glob("ep_*") if int(path.name[3:]) >= 160
                      and (path / "observed.jsonl").is_file())
    selected = rng.sample(episodes, min(limit, len(episodes)))
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as executor:
        rows = list(itertools.chain.from_iterable(executor.map(sample_phases, selected)))
    model = ActionDetector(classes=3).cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
    train_rows = [(pixels, label) for pixels, label, ep in rows if ep % 7]
    heldout = [(pixels, label) for pixels, label, ep in rows if not ep % 7]
    x_train, y_train = zip(*train_rows)
    x_heldout, y_heldout = zip(*heldout)
    criterion = nn.CrossEntropyLoss(weight=torch.tensor([2., 1., 1.], device="cuda"))
    train_loader = batches(x_train, y_train, shuffle=True)
    heldout_loader = batches(x_heldout, y_heldout, batch=256)
    print(f"Training phase detector on {len(x_train)} RGB samples, held out {len(x_heldout)}", flush=True)
    best = -1.
    for epoch in range(epochs):
        model.train()
        for image, target in train_loader:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                loss = criterion(model(image.cuda().float().div_(255)), target.cuda().long())
            loss.backward()
            optimizer.step()
        model.eval()
        predicted = []
        with torch.inference_mode():
            for image, _ in heldout_loader:
                predicted.extend(model(image.cuda().float().div_(255)).argmax(1).cpu().tolist())
        truth = np.asarray(y_heldout)
        predicted = np.asarray(predicted)
        recalls = [float((predicted[truth == label] == label).mean()) for label in np.unique(truth)]
        balanced = float(np.mean(recalls))
        print(f"epoch={epoch+1} mean_recall={balanced:.3f} per_class={recalls}", flush=True)
        if balanced > best:
            torch.save({"weights": model.state_dict(), "balanced_accuracy": balanced}, PHASE_TARGET)
            best = balanced


def detect_phases(numbers, output):
    model = ActionDetector(classes=3).cuda().eval()
    best = torch.load(PHASE_TARGET, map_location="cuda", weights_only=False)
    model.load_state_dict(best["weights"])
    results = {}
    for number in numbers:
        with av.open(str(VIDEOS / f"ep_{number}.mp4")) as reader:
            frames = [image_array(frame.to_image()) for frame in reader.decode(video=0)]
        images = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).cuda().float().div_(255)
        with torch.inference_mode():
            probabilities = model(images).softmax(dim=1).cpu().numpy()
        results[f"ep_{number}"] = probabilities.round(4).tolist()
    output.write_text(json.dumps(results, indent=2))


def detect(numbers, output):
    model = ActionDetector().cuda().eval()
    # This checkpoint is written by our own train command above.
    weights = torch.load(TARGET, map_location="cuda", weights_only=False)
    model.load_state_dict(weights["weights"])
    report = {}
    for number in numbers:
        video = VIDEOS / f"ep_{number}.mp4"
        with av.open(str(video)) as reader:
            frames = [image_array(frame.to_image()) for frame in reader.decode(video=0)]
        inputs = torch.from_numpy(np.stack(frames)).permute(0, 3, 1, 2).cuda().float().div_(255)
        with torch.inference_mode():
            likelihood = model(inputs).sigmoid().cpu().numpy()
        report[f"ep_{number}"] = {"p": likelihood.round(4).tolist(),
                                  "threshold": weights["threshold"]}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["train", "detect", "train-phases", "detect-phases"])
    parser.add_argument("--limit", type=int, default=280)
    parser.add_argument("--episodes", nargs="+", type=int, default=[4, 16, 28, 40, 52, 64, 76, 88])
    parser.add_argument("--out", type=Path, default=ROOT / "输出/RGB识别/manipulation.json")
    parser.add_argument("--epochs", type=int, default=7)
    args = parser.parse_args()
    if args.mode == "train":
        train(args.limit)
    elif args.mode == "train-phases":
        train_phases(args.limit, args.epochs)
    elif args.mode == "detect-phases":
        detect_phases(args.episodes, args.out)
    else:
        detect(args.episodes, args.out)


if __name__ == "__main__":
    main()
