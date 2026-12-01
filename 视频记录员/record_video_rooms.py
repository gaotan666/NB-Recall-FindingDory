"""Record room visits from the video independently of evaluation questions."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from generate import Reader, parse, read_video
from read_with_trained_model import VIDEO
from submission3_video_metadata import atomic_json

PROMPT = """These numbered stills come from one robot video, in chronological order. Group the
numbers printed under stills that show the camera in the same physical room. Use the actual
walls, doorways, flooring, and persistent furniture to track a room when the camera turns or
returns. If the view looks into another room from a doorway, use the room where the camera is
standing. Different rooms of the same kind must be separate groups. Omit ambiguous numbers.
Output only JSON {"rooms":[[0,4,8],[12,16]]}. The numbers in the example are just format.
Use each printed frame number at most once. /no_think"""


def contact_sheet(pictures, indices):
    width, height, footer, columns = 166, 166, 20, 6
    image = Image.new("RGB", (columns*width, ((len(indices)+columns-1)//columns)*(height+footer)), "#222222")
    font = ImageFont.load_default(size=16)
    draw = ImageDraw.Draw(image)
    for i, time in enumerate(indices):
        x, y = (i%columns)*width, (i//columns)*(height+footer)
        view = ImageOps.contain(pictures[time], (width-2, height-2))
        image.paste(view, (x+(width-view.width)//2, y+(height-view.height)//2))
        draw.text((x+width//2, y+height+footer//2), str(time), fill="white", font=font, anchor="mm")
    return image


def room_tracks(answer, indices):
    groups = answer.get("rooms")
    if not isinstance(groups, list):
        return []
    allowed, seen, output = set(indices), set(), []
    for values in groups:
        if not isinstance(values, list):
            continue
        frames = {v for v in values if type(v) is int and v in allowed}
        if frames & seen:
            return []
        if frames:
            output.append(sorted(frames))
            seen.update(frames)
    return output if len(seen) >= len(allowed)//2 else []


def generate(args):
    args.out.mkdir(parents=True, exist_ok=True)
    reader = Reader()
    for begin in range(0, len(args.episodes), 4):
        numbers = [n for n in args.episodes[begin:begin+4] if not (args.out/f"ep_{n}.json").is_file()]
        if not numbers:
            continue
        pictures, requests, samples = {}, [], []
        for image_id, number in enumerate(numbers):
            _, frames = read_video(VIDEO / f"ep_{number}.mp4", 96)
            indices = [i for i in sorted(frames) if i % 4 == args.sample_offset]
            pictures[image_id] = contact_sheet(frames, indices)
            samples.append(indices)
            requests.append([("Actual video scene sequence. Read the frame numbers under the tiles.", [image_id])])
        outputs = reader.read_batch(requests, pictures, PROMPT, size=1056, max_tokens=144,
                                    assistant_prefix='{"rooms":[')
        for number, indices, reply in zip(numbers, samples, outputs, strict=True):
            tracks = room_tracks(parse(reply), indices)
            atomic_json(args.out / f"ep_{number}.json", {"episode_id": number, "room_tracks": tracks,
                        "sampled_frames": indices, "raw_model_output": reply})
            print(f"ep_{number}: {len(tracks)} rooms, {sum(map(len, tracks))} frames", flush=True)


def bundle(args):
    data = json.loads(args.records.read_text())
    if len(data["episodes"]) != 100:
        raise ValueError("Expected 100 videos")
    for record in data["episodes"]:
        path = args.room_records / f"ep_{record['episode_id']}.json"
        if args.fill_empty and (record.get("room_tracks") or not path.is_file()):
            continue
        room = json.loads(path.read_text())
        if room["episode_id"] != record["episode_id"]:
            raise ValueError("Room evidence refers to the wrong video")
        record["room_tracks"] = room["room_tracks"]
    atomic_json(args.out, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("generate", "bundle"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--room-records", type=Path)
    parser.add_argument("--episodes", type=int, nargs="+", default=[])
    parser.add_argument("--sample-offset", type=int, choices=range(4), default=0)
    parser.add_argument("--fill-empty", action="store_true")
    args = parser.parse_args()
    if args.mode == "generate" and args.episodes:
        generate(args)
    elif args.mode == "bundle" and args.records and args.room_records:
        bundle(args)
    else:
        parser.error("Supply episode IDs for generation or both input paths for bundling")
