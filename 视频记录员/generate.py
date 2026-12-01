"""Read an egocentric rearrangement video and write an episode-style record."""

import argparse
import itertools
import json
import re
from pathlib import Path
from collections import Counter
from tempfile import NamedTemporaryFile

import av
import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration

ROOT = Path(__file__).resolve().parent
MODEL = ROOT.parent / "models/Qwen3.5-9B"
ACTION_TAGS = {"snap_object", "desnap_object", "full_body_action", "manipulation_mode", "empty_action"}
FIELDS = ("object_category", "start_receptacle", "goal_receptacle",
          "color", "shape", "material", "print_or_design", "functionality")

OVERVIEW_PROMPT = """These are consecutive views of a robot moving items in a home,
ordered by frame number. Locate the manipulation events. A pickup happens when
the gripper approaches a support and takes the object. A placement is when the
gripper brings the object to another support and leaves it there. Ignore
navigation and motions with no object transfer. Output one representative
observed frame per action, using only the frame numbers shown. Pair pickup and
placement in temporal order. Return JSON only:
{"transfers":[{"pick":17,"place":30}]}
The sample numbers illustrate format only. Use null for an unobserved pickup or
placement. Return an empty list if no transfer is visible. /no_think"""

DETAIL_PROMPT = """You label one proposed object transfer in a robot video.
The pickup photos are the source, and the placement photos are the destination.
Track the small item that the gripper actually moves using changes between
the images. The source or destination is the furniture SURFACE supporting the
item. Do not name a nearby unrelated item or furniture. Name only a category
you can infer from the given images. Use a short English noun or null.
Use distinct everyday labels such as table, counter, shelf, cabinet, chair, stool,
sofa, bed, washing machine, and chest of drawers, as appropriate.
Return JSON only, with keys object_category, start_receptacle, goal_receptacle,
color, shape, material, print_or_design, functionality, pick_frame, place_frame,
and status (confirmed, uncertain, or no_transfer). Frame numbers must be from
their own photo sets. Use null for anything not visible or not identifiable.
/no_think"""

ALIASES = {"washing machine": "washer dryer", "washer": "washer dryer",
           "shelf": "shelves", "sofa": "couch", "dresser": "chest of drawers",
           "cell phone": "cellphone", "mobile phone": "cellphone",
           "tape roll": "tape", "roll of tape": "tape", "gray": "grey"}


def clean(value):
    if not isinstance(value, str):
        return None
    label = re.sub(r"[^a-z0-9]+", " ", value.lower()).strip()
    label = re.sub(r"^(a|an|the) ", "", label)
    if label in {"", "none", "null", "unknown", "uncertain", "not visible", "n a"}:
        return None
    return ALIASES.get(label, label).replace(" ", "_")


def parse(raw):
    try:
        result = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
        return result if isinstance(result, dict) else {}
    except (ValueError, TypeError):
        return {}


def read_video(path, limit):
    with av.open(str(path)) as container:
        count = container.streams.video[0].frames
    if not count:
        with av.open(str(path)) as container:
            count = sum(1 for _ in container.decode(video=0))
    if not count:
        raise ValueError(f"Empty video: {path}")
    selected = (set(range(count)) if count <= limit else
                {round(i * (count - 1) / (limit - 1)) for i in range(limit)})
    with av.open(str(path)) as container:
        frames = {i: frame.to_image() for i, frame in enumerate(container.decode(video=0))
                  if i in selected}
    if frames.keys() != selected:
        raise ValueError(f"Could not decode all selected frames: {path}")
    return count, frames


class Reader:
    def __init__(self, *, quantized=False):
        self.processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
        model_options = {}
        if quantized:
            from transformers import BitsAndBytesConfig

            model_options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL, local_files_only=True, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            attn_implementation="sdpa", **model_options).eval()

    def prepare(self, sections, frames, instruction, size):
        content = [{"type": "text", "text": instruction}]
        for title, ids in sections:
            content.append({"type": "text", "text": title})
            for index in ids:
                content.extend([{"type": "text", "text": f"Frame {index}"},
                                {"type": "image", "image": frames[index],
                                 "min_pixels": 128 * 128, "max_pixels": size * size}])
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        images, _ = process_vision_info(messages, image_patch_size=16)
        return text, images

    def read_batch(self, jobs, frames, instruction, size, max_tokens, assistant_prefix=""):
        prepared = [self.prepare(job, frames, instruction, size) for job in jobs]
        text = [prompt + assistant_prefix for prompt, _ in prepared]
        images = list(itertools.chain.from_iterable(photos for _, photos in prepared))
        inputs = self.processor(text=text, images=images, padding=True, padding_side="left",
                                return_tensors="pt").to("cuda:0")
        with torch.inference_mode():
            tokens = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_tokens)
        responses = self.processor.batch_decode(tokens[:, inputs.input_ids.shape[1]:], skip_special_tokens=True)
        return [assistant_prefix + response for response in responses]

    def read(self, sections, frames, instruction, size, max_tokens):
        return self.read_batch([sections], frames, instruction, size, max_tokens)[0]


def is_frame(frame, choices):
    return type(frame) is int and frame in choices


def video_proposals(reader, frames):
    raw = reader.read([("Chronological video", list(frames))], frames,
                      OVERVIEW_PROMPT, size=192, max_tokens=768)
    payload = parse(raw)
    transfers = payload.get("transfers")
    if not isinstance(transfers, list):
        raise ValueError(f"Cannot read transfer proposals: {raw[:500]}")
    pairs = set()
    for item in transfers:
        if not isinstance(item, dict):
            continue
        pick = item.get("pick")
        place = item.get("place")
        pick = pick if is_frame(pick, frames) else None
        place = place if is_frame(place, frames) else None
        if pick is None and place is None:
            continue
        if pick is not None and place is not None and pick >= place:
            continue
        pairs.add((pick, place))
    ordered = sorted(pairs, key=lambda pair: (
        pair[0] if pair[0] is not None else pair[1],
        pair[1] if pair[1] is not None else float("inf")))
    return ordered, raw


def memory_proposals(path, frames):
    with path.open() as handle:
        rows = [json.loads(line) for line in handle]
    if [row["clip_index"] for row in rows] != list(frames):
        raise ValueError(f"Stage A memory has different frame indices from this video: {path}")
    actions = []
    for row in rows:
        nodes = (row.get("prediction") or {}).get("nodes", [])
        action = next((node["content"].get("action") for node in nodes
                       if node["type"] == "Event"), None)
        actions.append((row["clip_index"], action))
    anchors = []
    for active, group in itertools.groupby(actions, key=lambda item: item[1] in ACTION_TAGS):
        segment = list(group)
        if not active or all(action == "empty_action" for _, action in segment):
            continue
        decisive = [index for index, action in segment if action in {"snap_object", "desnap_object"}]
        anchors.append(decisive[0] if decisive else segment[len(segment) // 2][0])
    return list(zip(anchors[::2], anchors[1::2] + [None])), rows


def detector_proposals(action_data, memory_pairs):
    likelihood = action_data["p"]
    threshold = action_data["threshold"]
    hints = {frame for pair in memory_pairs for frame in pair if frame is not None}
    anchors = []
    for likely, group in itertools.groupby(enumerate(likelihood), key=lambda row: row[1] >= threshold):
        segment = list(group)
        if not likely:
            continue
        matching = [frame for frame, _ in segment if frame in hints]
        strongest = max(score for _, score in segment)
        if len(segment) == 1 and not matching and strongest < min(.95, threshold + .20):
            continue
        center = segment[len(segment)//2][0]
        anchors.append(min(matching, key=lambda frame: abs(frame-center)) if matching else center)
    if len(anchors) < 2 or len(anchors) % 2:
        return memory_pairs
    return list(zip(anchors[::2], anchors[1::2]))


def frame_window(indices, frame):
    if frame is None:
        return []
    index = indices.index(frame)
    return indices[max(0, index - 2):index + 3]


def visual_hints(rows, frame_range):
    counts = Counter()
    for index in frame_range:
        nodes = (rows[index].get("prediction") or {}).get("nodes", [])
        counts.update({node["content"]["category"] for node in nodes
                       if node.get("type") == "Fact" and node.get("content", {}).get("category")})
    return ", ".join(name for name, _ in counts.most_common(8))


def detail_inputs(frames, pick, place, memory_rows=None):
    indices = list(frames)
    pick_window = frame_window(indices, pick)
    place_window = frame_window(indices, place)
    if pick_window and place_window:
        split = (pick + place) / 2
        pick_window = [i for i in pick_window if i <= split]
        place_window = [i for i in place_window if i > split]
    sections = [("Pickup photos" if pick_window else "Pickup not observed", pick_window),
                ("Placement photos" if place_window else "Placement not observed", place_window)]
    if memory_rows:
        sections = [(title + ". Independent preliminary image tags: " + visual_hints(memory_rows, ids)
                     + ". Tags can miss the moved item. Verify from the images.", ids)
                    for title, ids in sections]
    return sections, pick_window, place_window


def detail_record(raw, pick, place, pick_window, place_window):
    row = parse(raw)
    record = {field: clean(row.get(field)) for field in FIELDS}
    status = row.get("status")
    record["status"] = (status if status in ("confirmed", "uncertain", "no_transfer")
                        else "uncertain")
    for phase, anchor, window in (("pick", pick, pick_window), ("place", place, place_window)):
        frame = row.get(f"{phase}_frame")
        record[f"{phase}_frame"] = frame if is_frame(frame, window) else anchor
        record[f"{phase}_anchor"] = anchor
    if not pick_window:
        record["start_receptacle"] = None
    if not place_window:
        record["goal_receptacle"] = None
    if not record["object_category"] and record["status"] == "confirmed":
        record["status"] = "uncertain"
    record["evidence_frames"] = {"pick": pick_window, "place": place_window}
    record["raw_model_output"] = raw
    return record


def describe(reader, frames, pick, place, memory_rows=None):
    sections, pick_window, place_window = detail_inputs(frames, pick, place, memory_rows)
    raw = reader.read(sections, frames, DETAIL_PROMPT, size=448, max_tokens=420)
    return detail_record(raw, pick, place, pick_window, place_window)


def describe_events(reader, frames, pairs, memory_rows, batch_size):
    if batch_size == 1:
        return [describe(reader, frames, pick, place, memory_rows) for pick, place in pairs]
    output = []
    for start in range(0, len(pairs), batch_size):
        selected = pairs[start:start+batch_size]
        jobs = [detail_inputs(frames, pick, place, memory_rows) for pick, place in selected]
        responses = reader.read_batch([job[0] for job in jobs], frames, DETAIL_PROMPT, size=448,
                                      max_tokens=420)
        output.extend(detail_record(raw, pick, place, pick_window, place_window)
                      for raw, (pick, place), (_, pick_window, place_window)
                      in zip(responses, selected, jobs, strict=True))
    return output


def candidate(name, identifier, category):
    return {"object_name": name, "object_id": identifier, "object_category": category,
            "position": None, "view_points": []}


def export_episode(video, number, frames, events, *, memory_used):
    match = re.fullmatch(r"ep_(\d+)", video.stem)
    episode = {"episode_id": int(match[1]) if match else video.stem,
               "targets": [], "target_receptacles": [], "goal_receptacles": [],
               "candidate_objects": [], "candidate_start_receps": [], "candidate_goal_receps": [],
               "events": [], "source": {"video": str(video.resolve()), "decoded_frames": number,
                                           "sampled_frame_indices": list(frames),
                                           "uses_video_derived_stage_a_memory": memory_used,
                                           "model": MODEL.name}}
    for event in events:
        if event["status"] == "no_transfer":
            continue
        index = len(episode["events"]) + 1
        names = [f"video_{role}_{index:03d}" for role in ("object", "start", "goal")]
        for offset, (group, field, name) in enumerate(zip(
                ("candidate_objects", "candidate_start_receps", "candidate_goal_receps"),
                ("object_category", "start_receptacle", "goal_receptacle"), names, strict=True)):
            episode[group].append(candidate(name, 3 * index + offset, event[field]))
        episode["targets"].append(names[0])
        episode["target_receptacles"].append([names[1], None])
        episode["goal_receptacles"].append([names[2], None])
        episode["events"].append({"order": index, **event})
    return episode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "输出")
    parser.add_argument("--stage-a-cache", type=Path,
                        help="Optional directory containing per-video observations.jsonl")
    parser.add_argument("--without-tags", action="store_true",
                        help="Only use Stage A to locate actions, leaving category detection to the images.")
    parser.add_argument("--detected-actions", type=Path,
                        help="Optional frame probabilities generated by the RGB action detector.")
    parser.add_argument("--max-frames", type=int, default=96)
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()
    if not 2 <= args.max_frames <= 192:
        parser.error("--max-frames must be between 2 and 192")
    if not 1 <= args.batch_size <= 8:
        parser.error("--batch-size must be between 1 and 8")
    if len({video.stem for video in args.videos}) != len(args.videos):
        parser.error("Each input video must have a unique file name")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.detected_actions and not args.stage_a_cache:
        parser.error("--detected-actions currently requires a matching Stage A cache")
    action_probabilities = (json.loads(args.detected_actions.read_text())
                            if args.detected_actions else {})
    for video in args.videos:
        if not video.is_file():
            parser.error(f"Video file does not exist: {video}")
        destination = args.out_dir / f"{video.stem}.json"
        if destination.exists():
            parser.error(f"Output already exists: {destination}")
    reader = Reader()
    for video in args.videos:
        destination = args.out_dir / f"{video.stem}.json"
        count, frames = read_video(video, args.max_frames)
        memory_rows = None
        if args.stage_a_cache:
            pairs, memory_rows = memory_proposals(
                args.stage_a_cache / video.stem / "observations.jsonl", frames)
            if action_probabilities:
                if len(action_probabilities[video.stem]["p"]) != len(frames):
                    raise ValueError("Action detector frames do not align with sampled video")
                pairs = detector_proposals(action_probabilities[video.stem], pairs)
            overview = None
        else:
            pairs, overview = video_proposals(reader, frames)
        print(f"{video.name}: {len(pairs)} proposed transfers", flush=True)
        events = describe_events(reader, frames, pairs, None if args.without_tags else memory_rows,
                                 args.batch_size)
        episode = export_episode(video, count, frames, events, memory_used=bool(args.stage_a_cache))
        episode["source"]["uses_rgb_action_detector"] = bool(action_probabilities)
        episode["source"]["event_batch_size"] = args.batch_size
        payload = {"format": "video_episode_record_v1", "episodes": [episode],
                   "audit": {"proposed_transfers": pairs, "overview_model_output": overview,
                             "rejected_transfers": [r for r in events if r["status"] == "no_transfer"]}}
        with NamedTemporaryFile(dir=destination.parent, mode="w", encoding="utf-8",
                                prefix=f".{video.stem}.", suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
        try:
            temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
            destination.hardlink_to(temporary)
        finally:
            temporary.unlink()
        print(f"{destination}: {len(episode['events'])} records", flush=True)


if __name__ == "__main__":
    main()
