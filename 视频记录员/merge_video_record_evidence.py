"""Combine complementary visual reads of the same transfer."""

import argparse
import json
from pathlib import Path

from submission3_video_metadata import ATTRIBUTE_FIELDS, atomic_json, canonical

ROLES = ("object_category", "start_receptacle", "goal_receptacle")
CANDIDATES = ("candidate_objects", "candidate_start_receps", "candidate_goal_receps")


def alignment(primary, specialist):
    key = ("pick_anchor", "place_anchor")
    points = [primary.get(field) for field in key]
    if None in points:
        return None
    options = []
    for alternate in specialist:
        location = [alternate.get(field) for field in key]
        if None not in location:
            differences = [abs(a-b) for a,b in zip(points, location, strict=True)]
            if max(differences) <= 2:
                options.append((sum(differences), alternate))
    return min(options, key=lambda row: row[0])[1] if options else None


def merge(base, specialists, output):
    records = json.loads(base.read_text())
    for episode in records["episodes"]:
        ep = episode["episode_id"]
        alternate, = json.loads((specialists / f"ep_{ep}.json").read_text())["episodes"]
        for index, event in enumerate(episode["events"]):
            source = alignment(event, alternate["events"])
            if source is None:
                continue
            read = source.get("trained_reader", {})
            event["trained_reader"] = read
            for role, candidates in zip(ROLES, CANDIDATES, strict=True):
                value = canonical(read.get(role))
                if not value:
                    continue
                current = canonical(event.get(role))
                visual = {canonical(name): p for name,p in event.get("visual_candidates", {}).get(role, [])}
                visual_read = canonical(event.get(f"vlm_{role}"))
                corroborated = value == visual_read or visual.get(value, 0.) >= .42
                if role == "object_category":
                    corroborated |= value == canonical(event.get("unprompted_object_category"))
                visual[value] = max(visual.get(value, 0.), .62 if corroborated else .36)
                event.setdefault("visual_candidates", {})[role] = sorted(
                    visual.items(), key=lambda item: -item[1])[:6]
                if current and (not corroborated or visual.get(current, 0.) >= .70):
                    continue
                event[role] = value
                episode[candidates][index]["object_category"] = value
                if value != current:
                    for field in ("estimated_entities", "estimated_positions"):
                        event.setdefault(field, {}).pop(role, None)
                    position = source.get("estimated_positions", {}).get(role)
                    event["estimated_positions"][role] = position
                    episode[candidates][index]["position"] = position
                    if role == "object_category":
                        event.update({field: read.get(field) for field in ATTRIBUTE_FIELDS})
        episode["source"]["independent_transfer_field_review"] = str(specialists.resolve())
    atomic_json(output, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path, required=True)
    parser.add_argument("--specialists", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    merge(args.records, args.specialists, args.out)


if __name__ == "__main__":
    main()
