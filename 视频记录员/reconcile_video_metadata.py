"""Reconcile video observations into one episode file before decoding questions."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from calibrate_visual_metadata import estimate_position, normalize, visual_positions
from generate import parse
from merge_video_record_evidence import CANDIDATES, ROLES, alignment
from submission3_video_metadata import ARCHIVE, ATTRIBUTE_FIELDS, atomic_json, canonical, property_label

MEMORY = ARCHIVE / "data/stage_c_video_memory/validation"


def read_records(path):
    files = sorted(path.glob("ep_*.json")) if path.is_dir() else [path]
    records = {}
    for file in files:
        for row in json.loads(file.read_text())["episodes"]:
            number = row["episode_id"]
            if number in records:
                raise ValueError(f"Repeated video {number} in {path}")
            records[number] = row
    return records


def role_labels(event, visual_reads, specialist_reads, role):
    observations = defaultdict(dict)

    def vote(family, value, strength):
        label = canonical(value)
        if label:
            observations[label][family] = max(strength, observations[label].get(family, 0.))

    vlm_labels = [canonical(row.get(role)) for row in visual_reads if row]
    for name in set(vlm_labels):
        if name:
            vote("video_vlm", name, 1. if vlm_labels.count(name) >= 2 else .55)
    near_labels = [canonical(row.get("trained_reader", {}).get(role)) for row in specialist_reads if row]
    for name in set(near_labels):
        if name:
            vote("transfer_reader", name, 1. if near_labels.count(name) >= 2 else .60)
    head = event.get(f"rgb_{role}") or {}
    if head.get("confidence", 0.) >= .52:
        vote("rgb_classifier", head.get("label"), float(head["confidence"]))
    for label, strength in event.get("visual_candidates", {}).get(role, []):
        if float(strength) >= .48:
            vote("video_memory", label, float(strength))
    return observations


def update_attributes(event, label, views, specialists):
    sources = [row for row in views if row]
    original_observation = parse(event.get("raw_model_output") or "")
    if original_observation:
        sources.append(original_observation)
    sources.extend(row.get("trained_reader", {}) for row in specialists if row)
    sources = [row for row in sources if canonical(row.get("object_category")) == label]
    for field in ATTRIBUTE_FIELDS:
        observed = Counter(property_label(field, row.get(field)) for row in sources if row.get(field))
        previous = property_label(field, event.get(field))
        if (previous and canonical(original_observation.get("object_category")) == label
                and property_label(field, original_observation.get(field)) == previous):
            continue
        values = [name for name, count in observed.items() if name and (count >= 2 or name == previous)]
        event[field] = values[0] if len(values) == 1 else None
    event["attribute_hypotheses"] = {}


def update_episode(episode, visual_sources, specialist_sources, replace_primary, reviewed=None,
                   minimum_families=2):
    positions = None
    candidate_count, primary_count = 0, 0
    for index, event in enumerate(episode["events"]):
        views = [alignment(event, source["events"]) for source in visual_sources]
        specialists = [alignment(event, source["events"]) for source in specialist_sources]
        for role, candidate_key, phase in zip(ROLES, CANDIDATES, ("place", "pick", "place"), strict=True):
            readings = role_labels(event, views, specialists, role)
            old = canonical(event.get(role))
            accepted = [(sum(evidence.values()), name) for name, evidence in readings.items()
                        if len(evidence) >= minimum_families and sum(evidence.values()) >= 1.18]
            if not accepted:
                continue
            accepted.sort(reverse=True)
            strength, label = accepted[0]
            if label == old or (len(accepted) > 1 and strength - accepted[1][0] < .20):
                continue
            previous_strength = sum(readings.get(old, {}).values())
            may_replace = strength >= 1.55 and strength - previous_strength >= .55
            if may_replace:
                event.setdefault("field_review_options", {})[role] = {"current": old, "alternative": label}
            if reviewed is not None and canonical(reviewed.get(event["order"], {}).get(role)) != label:
                continue
            options = {canonical(name): float(v)
                       for name, v in event.get("visual_candidates", {}).get(role, [])}
            confidence = .72 if len(readings[label]) >= 3 else .58
            if confidence > options.get(label, 0.):
                options[label] = confidence
                event.setdefault("visual_candidates", {})[role] = sorted(options.items(), key=lambda pair: -pair[1])[:6]
                candidate_count += 1
            if not replace_primary or not may_replace:
                continue
            if positions is None:
                positions = visual_positions(MEMORY / f"ep_{episode['episode_id']}" / "observations.jsonl")
            event[role] = label
            event.setdefault("estimated_entities", {}).pop(role, None)
            new_position = estimate_position(positions, normalize(label), event.get(f"{phase}_anchor"))
            event.setdefault("estimated_positions", {}).pop(role, None)
            if new_position is not None:
                event["estimated_positions"][role] = new_position
            candidate = episode[candidate_key][index]
            candidate.update(object_category=label, position=new_position,
                             position_source="estimated_from_RGB" if new_position is not None else None)
            if role == "object_category":
                update_attributes(event, label, views, specialists)
            primary_count += 1
    return candidate_count, primary_count


def run(args):
    base = read_records(args.base)
    visual = [read_records(path) for path in args.visual_reads]
    specialists = [read_records(path) for path in args.specialist_reads]
    if len(base) != 100 or any(rows.keys() != base.keys() for rows in visual + specialists):
        raise ValueError("Every source must cover the same 100 videos")
    reviews = {}
    if args.reviewed:
        reviews = {number: {item["order"]: item["fields"] for item in row["field_reviews"]}
                   for number, row in read_records(args.reviewed).items()}
        if reviews.keys() != base.keys():
            raise ValueError("The visual review must cover the same videos")
    counts = [update_episode(row, [source[number] for source in visual],
                             [source[number] for source in specialists], args.update_primary,
                             reviews.get(number) if args.reviewed else None, args.minimum_families)
              for number, row in sorted(base.items())]
    atomic_json(args.out, {"format": "video_episode_record_v1", "episodes": [base[i] for i in sorted(base)],
                          "sources": {"base": str(args.base), "visual_reads": list(map(str, args.visual_reads)),
                                      "specialists": list(map(str, args.specialist_reads)),
                                      "updates_primary_fields": args.update_primary,
                                      "minimum_families": args.minimum_families,
                                      "video_review": str(args.reviewed) if args.reviewed else None}})
    print(f"100 videos: {sum(a for a, _ in counts)} candidate fields, {sum(b for _, b in counts)} primary fields", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--visual-reads", type=Path, nargs="+", required=True)
    parser.add_argument("--specialist-reads", type=Path, nargs="+", required=True)
    parser.add_argument("--update-primary", action="store_true")
    parser.add_argument("--minimum-families", type=int, choices=(2, 3), default=2)
    parser.add_argument("--reviewed", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    run(parser.parse_args())
