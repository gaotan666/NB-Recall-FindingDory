"""Revisit action images when the generated record lacks a named relation."""

import argparse
import collections
import json
import re
from pathlib import Path

from generate import ROOT, Reader, parse, read_video

VIDEO = ROOT.parent / "data/findingdory-subsampled-96/videos/val"
PROMPT = """Given the chronological robot transfers below, answer each question
with ONE event number, not a frame index. Each event starts with a pickup and
ends with a placement. Locate the event for the actual requested object or
furniture, including any before/after relationship. For instance, if asked
for the item after the plate and the plate is event 2, answer event 3.
Labels in the event summaries are preliminary. Use the video images to resolve
identity. Abstain (event null) when object identity, attribute, or requested
event is unclear. Do not guess. Return only JSON of the form
{"answers":[{"id":0,"event":2,"certainty":"high"}]}.
Use certainty high only if the evidence establishes the event and all required
relationships. The id above refers to a numbered question and is not an event
number. /no_think"""
ROOM_PROMPT = """Label the room the camera is currently in, using
only what is visibly in the video. The allowed labels are kitchen, dining_room,
living_room, bedroom, bathroom, hallway, office, utility_room and unknown.
Use the same labels consistently across frames. When looking through a door,
label the room on this side of the door. Return a single JSON object
{"rooms":["kitchen","unknown",...]} with one value for every provided image,
in the provided order. /no_think"""
ROOM_NAMES = {"kitchen", "dining_room", "living_room", "bedroom", "bathroom", "hallway", "office", "utility_room"}


def needed(row):
    if row["source"] != "fallback":
        return False
    text = row["question"].lower()
    if "did not" in text or "farthest" in text or "revisit" in text:
        return False
    return any(phrase in text for phrase in (
        "picked the ", "picked from the ", "where you placed the ", " ending the interaction",
        " starting the interaction", " between the interactions", " finished interacting",
        " started interacting", "colored object", "shaped object", "made of",
        "used for", "interacted object with", "you picked an object from", "you placed an object on",
    ))


def most_visited_room(reader, frames):
    indices = list(frames)
    rooms = []
    for subset in (indices[:48], indices[48:]):
        raw = reader.read([("Chronological views", subset)], frames, ROOM_PROMPT, size=224, max_tokens=500)
        names = parse(raw).get("rooms", [])
        if not isinstance(names, list) or len(names) != len(subset):
            names = ["unknown"] * len(subset)
        rooms.extend(name if isinstance(name, str) and name in ROOM_NAMES else "unknown" for name in names)
    totals = collections.Counter(room for room in rooms if room in ROOM_NAMES)
    ordered = totals.most_common(2)
    if sum(totals.values()) < 56 or not ordered or (len(ordered) == 2 and ordered[0][1] - ordered[1][1] < 4):
        return None, rooms
    winner = ordered[0][0]
    candidates = [i for i, room in enumerate(rooms) if room == winner]
    stable = max(candidates, key=lambda i: sum(room == winner for room in rooms[max(0, i-3):i+4]))
    return indices[stable], rooms


def pickup(text):
    return ("receptacle that you picked" in text or "room where you picked" in text or
            " you picked an object from" in text)


def choose_images(event):
    selected = []
    for phase in ("pick", "place"):
        index = event.get(f"{phase}_anchor")
        choices = event["evidence_frames"][phase]
        if index is None or not choices:
            continue
        # Give the model the approach frame as well as the center of the action.
        rows = list(dict.fromkeys((choices[0], index) if phase == "pick" else (index, choices[-1])))
        label = event.get("start_receptacle" if phase == "pick" else "goal_receptacle")
        selected.append((phase, label, rows))
    return selected


def run(args):
    data = json.loads(args.records.read_text())["episodes"]
    graphs = {episode["episode_id"]: episode for episode in data}
    predictions = json.loads(args.predictions.read_text())
    requested = set(args.episodes) or set(graphs)
    groups = collections.defaultdict(list)
    room_groups = collections.defaultdict(list)
    for key, row in predictions.items():
        ep = int(key.split(":")[0].removeprefix("ep_"))
        if ep in requested and needed(row):
            groups[ep].append((key, row["question"]))
        if args.rooms and ep in requested and "room that you spent most time in" in row["question"].lower():
            room_groups[ep].append((key, row["question"]))
    reader = Reader()
    args.out.mkdir(parents=True, exist_ok=True)
    for ep in sorted(requested):
        output = args.out / f"ep_{ep}.json"
        if output.exists():
            continue
        _, frames = read_video(VIDEO / f"ep_{ep}.mp4", 96)
        events = graphs[ep]["events"]
        sections = []
        for event in events:
            for phase, furniture, images in choose_images(event):
                sections.append((f"Event {event['order']} / {phase}. Tentative target: "
                                 f"{event['object_category']}; supporting surface: {furniture}", images))
        proposals = {}
        raw_responses = []
        questions = groups[ep]
        for offset in range(0, len(questions), 12):
            batch = questions[offset:offset+12]
            prompt = PROMPT + "\nQuestions:\n" + "\n".join(
                f"{i}: {q}" for i, (_, q) in enumerate(batch))
            raw = reader.read(sections, frames, prompt, size=336, max_tokens=600)
            raw_responses.append(raw)
            answers = parse(raw).get("answers", [])
            if not isinstance(answers, list):
                continue
            for answer in answers:
                if not isinstance(answer, dict) or answer.get("certainty") != "high":
                    continue
                q, event_index = answer.get("id"), answer.get("event")
                if type(q) is not int or not 0 <= q < len(batch) or type(event_index) is not int:
                    continue
                if not 1 <= event_index <= len(events):
                    continue
                key, question = batch[q]
                phase = "pick" if pickup(question.lower()) else "place"
                frame = events[event_index-1].get(f"{phase}_anchor")
                if frame is not None:
                    proposals[key] = {"frames": [frame], "source": "generated_record",
                                      "rule": "visual_recheck", "question": question}
        room_labels = []
        if room_groups[ep]:
            representative, room_labels = most_visited_room(reader, frames)
            if representative is not None:
                for key, question in room_groups[ep]:
                    proposals[key] = {"frames": [representative], "source": "generated_record",
                                      "rule": "visual_room_timeline", "question": question}
        output.write_text(json.dumps({"episode": ep, "proposals": proposals, "raw": raw_responses,
                                      "visual_room_timeline": room_labels},
                                     ensure_ascii=False, indent=2))
        print(f"ep_{ep}: visually resolved {len(proposals)}/{len(questions)} questions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", nargs="*", type=int, default=[])
    parser.add_argument("--rooms", action="store_true")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
