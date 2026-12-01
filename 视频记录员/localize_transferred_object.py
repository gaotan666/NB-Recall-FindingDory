"""Learn where to crop a held object from train replay boxes."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import itertools
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from calibrate_visual_metadata import TRAIN

WIDTH, HEIGHT = 112, 144
GRID_W, GRID_H = WIDTH // 8, HEIGHT // 8


class HeldObjectLocator(nn.Module):
    def __init__(self):
        super().__init__()
        layers = []
        channels = 3
        for feature_count in (32, 64, 96):
            layers.extend([nn.Conv2d(channels, feature_count, 3, stride=2, padding=1),
                           nn.BatchNorm2d(feature_count), nn.SiLU()])
            channels = feature_count
        layers.extend([nn.Conv2d(channels, channels, 3, padding=1), nn.BatchNorm2d(channels),
                       nn.SiLU(), nn.Conv2d(channels, 5, 1)])
        self.net = nn.Sequential(*layers)

    def forward(self, pixels):
        return self.net(pixels).flatten(2)


def data_loader(rows, shuffle):
    pixels = torch.from_numpy(np.stack([np.asarray(row[2], dtype=np.uint8) for row in rows]))
    boxes = np.asarray([row[3] for row in rows], dtype=np.float32) / 1000
    center = (boxes[:, :2] + boxes[:, 2:]) / 2
    grid = np.floor(center * [GRID_W, GRID_H]).astype(int)
    fields = np.concatenate((center, boxes[:, 2:] - boxes[:, :2]), axis=1)
    indices = grid[:, 0] + GRID_W * grid[:, 1]
    return DataLoader(TensorDataset(pixels.permute(0, 3, 1, 2), torch.from_numpy(indices),
                                    torch.from_numpy(fields)), batch_size=128, shuffle=shuffle, pin_memory=True)


def train(out, limit):
    from ground_handheld import prepare

    with gzip.open(TRAIN, "rt") as source:
        episodes = [e for e in json.load(source)["episodes"] if 160 <= int(e["episode_id"]) <= 1000]
    random.Random(214).shuffle(episodes)
    torch.manual_seed(214)
    with ThreadPoolExecutor(max_workers=12) as executor:
        rows = list(itertools.chain.from_iterable(executor.map(
            lambda e: prepare(e, keep_boxes=True), episodes[:limit])))
    train_rows = [row for row in rows if row[0] % 9]
    dev_rows = [row for row in rows if not row[0] % 9]
    train_dl, dev_dl = data_loader(train_rows, True), data_loader(dev_rows, False)
    model = HeldObjectLocator().cuda().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.002)
    best = -1
    print(f"Train boxes={len(train_rows)}, holdout boxes={len(dev_rows)}", flush=True)
    for epoch in range(12):
        model.train()
        for pixels, index, expected in train_dl:
            index, expected = index.cuda(), expected.cuda()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", torch.bfloat16):
                outputs = model(pixels.cuda().float().div_(255))
                at_center = outputs[:, 1:].gather(2, index[:, None, None].expand(-1, 4, 1))
                error = nn.functional.cross_entropy(outputs[:, 0], index)
                error += 8 * nn.functional.smooth_l1_loss(at_center.squeeze(2).sigmoid(), expected)
            error.backward()
            optimizer.step()
        model.eval()
        good, total = 0, 0
        with torch.inference_mode():
            for pixels, _, expected in dev_dl:
                outputs = model(pixels.cuda().float().div_(255))
                chosen = outputs[:, 0].argmax(1)
                detection = outputs[:, 1:].gather(2, chosen[:, None, None].expand(-1, 4, 1))
                result = detection.squeeze(2).sigmoid().cpu()
                deviation = (result[:, :2] - expected[:, :2]).abs()
                good += int(((deviation[:, 0] < .095) & (deviation[:, 1] < .095)).sum())
                total += len(pixels)
        quality = good / total
        print(f"Epoch={epoch+1} center_within_9.5_percent={quality:.3f}", flush=True)
        if quality > best:
            torch.save(model.state_dict(), out)
            best = quality


def predict_boxes(model, images):
    pixels = np.stack([np.asarray(image.resize((WIDTH, HEIGHT)), dtype=np.uint8) for image in images])
    pixels = torch.from_numpy(pixels).permute(0, 3, 1, 2).cuda().float().div_(255)
    with torch.inference_mode():
        outputs = model(pixels)
        scores = outputs[:, 0].softmax(1)
        highest = scores.topk(2, dim=1)
        estimates = outputs[:, 1:].gather(2, highest.indices[:, None, :].expand(-1, 4, 2))
        estimates = estimates.sigmoid().transpose(1, 2).cpu().numpy()
    result = []
    for each in estimates:
        center, sizes = each[:, :2], each[:, 2:]
        corners = np.concatenate((center-sizes/2, center+sizes/2), axis=1)
        result.append(np.clip(corners * 1000, 0, 1000).astype(int).tolist())
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=680)
    args = parser.parse_args()
    train(args.out, args.limit)
