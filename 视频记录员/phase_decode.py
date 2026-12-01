"""Build an alternating pick/place sequence using the two RGB action models."""

import argparse
import itertools
import json
import math
from pathlib import Path

from calibrate_visual_metadata import ROLES, estimate_position, normalize, visual_positions
from generate import export_episode, frame_window, read_video
from read_with_trained_model import MEMORY, ROOT, VIDEO, original_views
from train_episode_reader import ADAPTER, FIELDS, load_reader, predict


def action_groups(motion, phase, prior, accept_joint_evidence=False):
    inside = [p >= .55 or (i in prior and p >= .28 and max(phase[i][1:]) >= .55)
              for i, p in enumerate(motion)]
    groups = []
    for active, stream in itertools.groupby(range(len(inside)), key=inside.__getitem__):
        indices = list(stream)
        if not active:
            continue
        if len(indices) == 1:
            frame = indices[0]
            supported = (accept_joint_evidence and motion[frame] >= .72 and
                         max(phase[frame][1:]) >= .72)
            if motion[frame] < .85 and frame not in prior and not supported:
                continue
        row = {}
        for label, kind in enumerate(("pick", "place"), start=1):
            choices = [(max(.01, phase[index][label]) * (.75 + .25 * motion[index]),
                        index in prior, -abs(index - indices[len(indices)//2]), index)
                       for index in indices]
            confidence, _, _, frame = max(choices)
            # Prefer the previous representative if its evidence is comparable.
            nearby = [item for item in choices if item[1] and item[0] >= .88 * confidence]
            if nearby:
                confidence, _, _, frame = max(nearby)
            row[kind] = (frame, confidence)
        groups.append(row)
    return groups


def complete_pairs(groups):
    # State 0 has a complete sequence. State 1 has an unmatched pickup.
    states = [(0., []), (-float("inf"), [])]
    for candidates in groups:
        next_states = list(states)
        for state, key in enumerate(("pick", "place")):
            frame, confidence = candidates[key]
            score, items = states[state]
            transition = score + 1.35 + math.log(max(confidence, .01))
            if transition > next_states[1-state][0]:
                next_states[1-state] = (transition, items + [frame])
        states = next_states
    frames = states[0][1]
    return list(zip(frames[::2], frames[1::2], strict=True))


def infer(args):
    probabilities = json.loads(args.phases.read_text())
    motion = json.loads(args.motion.read_text())
    args.out.mkdir(exist_ok=True, parents=True)
    reader = None
    for number in args.episodes:
        ep = f"ep_{number}"
        seed = json.loads((args.seed / f"{ep}.json").read_text())
        previous, = seed["episodes"]
        original = previous["events"]
        prior = {row[f"{kind}_anchor"] for row in original for kind in ("pick", "place")}
        groups = action_groups(motion[ep]["p"], probabilities[ep], prior, args.accept_joint_evidence)
        windows = complete_pairs(groups)
        count, frames = read_video(VIDEO / f"{ep}.mp4", 96)
        positions = visual_positions(args.memory / ep / "observations.jsonl")
        records = []
        for pick, place in windows:
            reusable = [row for row in original if row["pick_anchor"] is not None and
                        row["place_anchor"] is not None and
                        abs(row["pick_anchor"] - pick) <= 1 and abs(row["place_anchor"] - place) <= 1]
            if reusable:
                row = dict(reusable[0])
            else:
                if reader is None:
                    reader = load_reader(args.reader_adapter)
                read = predict(*reader, original_views(frames, pick, place))
                row = {key: read.get(key) for key in ROLES + FIELDS}
                row.update({"status": "uncertain", "trained_reader": read, "visual_candidates": {},
                            "estimated_entities": {}})
                row["estimated_positions"] = {}
                for role, index in zip(ROLES, (place, pick, place), strict=True):
                    candidate_position = estimate_position(positions, normalize(row[role]), index)
                    if candidate_position is not None:
                        row["estimated_positions"][role] = candidate_position
            row["evidence_frames"] = {kind: frame_window(list(frames), anchor)
                                      for kind, anchor in (("pick", pick), ("place", place))}
            row.update(pick_anchor=pick, place_anchor=place, pick_frame=pick, place_frame=place)
            row["phase_evidence"] = {"pick": probabilities[ep][pick][1],
                                     "place": probabilities[ep][place][2]}
            records.append(row)
        generated = export_episode(VIDEO / f"{ep}.mp4", count, frames, records, memory_used=True)
        for field in ("nav_goal_pos", "nav_goal_pos_source", "visually_seen_categories"):
            generated[field] = previous.get(field)
        generated["source"] = {**previous["source"], "phase_alignment": "three-class RGB phase detector"}
        for row, event in enumerate(generated["events"]):
            for role, field in zip(ROLES, ("candidate_objects", "candidate_start_receps",
                                          "candidate_goal_receps"), strict=True):
                point = event["estimated_positions"].get(role)
                generated[field][row]["position"] = point
                generated[field][row]["position_source"] = "estimated_from_RGB" if point else None
        out = args.out / f"{ep}.json"
        out.write_text(json.dumps({"format": seed["format"], "episodes": [generated]},
                                  ensure_ascii=False, indent=2))
        print(ep, len(original), len(records), windows, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phases", type=Path, required=True)
    parser.add_argument("--motion", type=Path, default=ROOT / "输出/RGB识别/manipulation.json")
    parser.add_argument("--memory", type=Path, default=MEMORY)
    parser.add_argument("--reader-adapter", type=Path, default=ADAPTER)
    parser.add_argument("--seed", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", type=int, required=True)
    parser.add_argument("--accept-joint-evidence", action="store_true")
    infer(parser.parse_args())


if __name__ == "__main__":
    main()
