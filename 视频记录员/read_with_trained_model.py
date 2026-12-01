"""Generate a refined episode file with the transfer-reading LoRA."""

import argparse
import json
from pathlib import Path

from calibrate_visual_metadata import estimate_position, normalize, visual_positions
from generate import export_episode, read_video
from train_episode_reader import ADAPTER, BASE, FIELDS, ROLES, load_reader, predict_many

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
VIDEO = PROJECT / "data/findingdory-subsampled-96/videos/val"
MEMORY = PROJECT / "data/answer_evalset_3100_plus1000/original_video_memory/validation"


def original_views(pictures, pick, place):
    return [pictures[max(0, pick-1)], pictures[pick], pictures[place],
            pictures[min(95, place+1)]]


def high_confidence(actions, event):
    pick, place = event.get("pick_anchor"), event.get("place_anchor")
    return (type(pick) is int and type(place) is int and 0 <= pick < place < len(actions)
            and place-pick >= 3 and actions[pick] >= .92 and actions[place] >= .92)


def combine(event, learned, strategy, positions):
    result = dict(event)
    result["trained_reader"] = learned
    result["visual_candidates"] = dict(event.get("visual_candidates", {}))
    result["estimated_entities"] = dict(event.get("estimated_entities", {}))
    result["estimated_positions"] = dict(event.get("estimated_positions", {}))
    for role, phase in zip(ROLES, ("place", "pick", "place"), strict=True):
        label = learned.get(role)
        if not label:
            continue
        old = normalize(event.get(role))
        candidates = {name: p for name, p in event.get("visual_candidates", {}).get(role, [])}
        still_plausible = candidates.get(old, 0) >= .65
        assisted = (candidates.get(label, 0) >= .23 or not old or
                    normalize(event.get(f"vlm_{role}")) == label)
        if strategy == "reader" or (assisted and not still_plausible):
            result[role] = label
        if normalize(result.get(role)) != old:
            result["estimated_entities"].pop(role, None)
            found = estimate_position(positions, normalize(result[role]), event.get(f"{phase}_anchor"))
            if found:
                result["estimated_positions"][role] = found
            else:
                result["estimated_positions"].pop(role, None)
        if label != result.get(role):
            candidates[label] = max(candidates.get(label, 0), .34 if assisted else .25)
        result["visual_candidates"][role] = [
            [name, confidence] for name, confidence in sorted(candidates.items(), key=lambda x: -x[1])[:6]]
    if learned.get("object_category") == result.get("object_category"):
        for attr in FIELDS:
            if learned.get(attr):
                result[attr] = learned[attr]
    return result


def run(args):
    reader = None
    if args.contact_locator:
        from contact_crop_views import contact_views, load_locator

        locator = load_locator(args.contact_locator)
    action_rows = json.loads(args.action_data.read_text())
    args.out.mkdir(parents=True, exist_ok=True)
    for ep in args.episodes:
        episode = f"ep_{ep}"
        target = args.out / f"{episode}.json"
        if target.exists():
            continue
        seed = json.loads((args.records / f"{episode}.json").read_text())
        older, = seed["episodes"]
        video = VIDEO / f"{episode}.mp4"
        count, pictures = read_video(video, 96)
        positions = visual_positions(args.memory / episode / "observations.jsonl")
        events = list(older["events"])
        if args.restore_actions:
            events.extend(row for row in seed["audit"]["rejected_transfers"]
                          if high_confidence(action_rows[episode]["p"], row) or (
                              args.restore_actions == "all" and
                              row.get("pick_anchor") is not None and row.get("place_anchor") is not None))
        events.sort(key=lambda event: next(frame for frame in (
            event.get("pick_anchor"), event.get("place_anchor")) if frame is not None))
        refined = []
        cached_predictions = {}
        if args.reader_cache:
            cached, = json.loads((args.reader_cache / f"{episode}.json").read_text())["episodes"]
            cached_predictions = {
                (row.get("pick_anchor"), row.get("place_anchor")): row.get("trained_reader", {})
                for row in cached["events"]
            }
        requested = [(row.get("pick_anchor"), row.get("place_anchor")) for row in events
                     if (row.get("pick_anchor"), row.get("place_anchor")) not in cached_predictions
                     and row.get("pick_anchor") in pictures and row.get("place_anchor") in pictures]
        if requested and reader is None:
            reader = load_reader(args.reader_adapter, args.reader_base_model, args.reader_quantized)
        for first in range(0, len(requested), args.batch_size):
            batch = requested[first:first+args.batch_size]
            if args.contact_locator:
                views = contact_views(locator, pictures, batch)
            else:
                views = [original_views(pictures, pick, place) for pick, place in batch]
            cached_predictions.update(zip(batch, predict_many(*reader, views), strict=True))
        for event in events:
            pick, place = event.get("pick_anchor"), event.get("place_anchor")
            learned = cached_predictions.get((pick, place), {})
            result = combine(event, learned, args.strategy, positions)
            if result["status"] == "no_transfer" and learned.get("object_category"):
                result["status"] = "uncertain"
            refined.append(result)
        new = export_episode(video, count, pictures, refined, memory_used=True)
        for field in ("nav_goal_pos", "nav_goal_pos_source", "visually_seen_categories"):
            new[field] = older.get(field)
        new["source"] = {**older["source"], "transfer_reader": "fine-tuned on train video transfers",
                         "reader_strategy": args.strategy}
        for index, event in enumerate(new["events"]):
            for role, key in zip(ROLES, ("candidate_objects", "candidate_start_receps",
                                       "candidate_goal_receps"), strict=True):
                pos = event["estimated_positions"].get(role)
                new[key][index]["position"] = pos
                new[key][index]["position_source"] = "estimated_from_RGB" if pos else None
        target.write_text(json.dumps({"format": seed["format"], "episodes": [new]},
                                     ensure_ascii=False, indent=2))
        print(f"{episode}: {len(older['events'])} old / {len(new['events'])} generated transfers, "
              f"{sum(bool(event.get('trained_reader')) for event in new['events'])} model outputs", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--action-data", type=Path, default=ROOT/"输出/RGB识别/manipulation.json")
    parser.add_argument("--memory", type=Path, default=MEMORY)
    parser.add_argument("--episodes", nargs="+", type=int, required=True)
    parser.add_argument("--strategy", choices=("reader", "agreement"), default="agreement")
    parser.add_argument("--restore-actions", nargs="?", const="confident", choices=("confident", "all"))
    parser.add_argument("--reader-cache", type=Path)
    parser.add_argument("--reader-adapter", type=Path, default=ADAPTER)
    parser.add_argument("--reader-base-model", type=Path, default=BASE)
    parser.add_argument("--reader-quantized", action="store_true")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--contact-locator", type=Path)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 8:
        parser.error("--batch-size must be between 1 and 8")
    run(args)


if __name__ == "__main__":
    main()
