"""Package the two video-derived views as one episode file."""

import argparse
import json
from pathlib import Path

from audit import validate


def load(path):
    sources = sorted(path.glob("ep_*.json")) if path.is_dir() else [path]
    records = {}
    for source in sources:
        for episode in json.loads(source.read_text())["episodes"]:
            number = episode["episode_id"]
            if number in records:
                raise ValueError(f"Duplicate episode {number} in {path}")
            validate(episode)
            records[number] = episode
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--transfers", type=Path, required=True)
    parser.add_argument("--scene-context", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    transfers, scenes = load(args.transfers), load(args.scene_context)
    if not transfers or transfers.keys() != scenes.keys():
        raise ValueError("The two video views must have the same episode IDs")
    episodes = []
    for number in sorted(transfers):
        transfer, scene = transfers[number], scenes[number]
        if transfer["source"]["sampled_frame_indices"] != scene["source"]["sampled_frame_indices"]:
            raise ValueError(f"Different frame indices for episode {number}")
        episodes.append({**transfer, "scene_context": scene})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format": "video_episode_record_v1", "episodes": episodes}
    temporary = args.out.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(args.out)
    print(f"Saved both video views for {len(episodes)} episodes to {args.out}")


if __name__ == "__main__":
    main()
