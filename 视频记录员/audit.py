"""Check generated record integrity and compare categories to reference by transfer order."""

import argparse
import collections
import gzip
import json
import re
from pathlib import Path


def asset(name):
    return re.sub(r"_:\d+$", "", name.split("|")[0].removesuffix(".object_config.json"))


def normalize(text):
    return (text or "").lower().replace(" ", "_")


def index_receps(entries):
    return {entry["object_name"]: entry for entry in entries}


def validate(episode):
    size = len(episode["events"])
    fields = ("targets", "target_receptacles", "goal_receptacles",
              "candidate_objects", "candidate_start_receps", "candidate_goal_receps")
    if any(len(episode[field]) != size for field in fields):
        raise ValueError(f"Different numbers of events and candidate objects: {episode['episode_id']}")
    for references, candidates in zip(fields[:3], fields[3:], strict=True):
        by_name = index_receps(episode[candidates])
        ids = [item[0] if isinstance(item, list) else item for item in episode[references]]
        if len(by_name) != size or set(ids) != by_name.keys():
            raise ValueError(f"Broken links for {references}: {episode['episode_id']}")
    allowed = set(episode["source"]["sampled_frame_indices"])
    for event in episode["events"]:
        for phase in ("pick", "place"):
            frames = event["evidence_frames"][phase]
            frame = event[f"{phase}_frame"]
            if not set(frames) <= allowed or (frame is not None and frame not in frames):
                raise ValueError(f"Frame is outside visual evidence: {episode['episode_id']}")


def compare(generated, reference):
    counts = collections.Counter(generated=len(generated["events"]),
                                 reference=len(reference["targets"]),
                                 paired=min(len(generated["events"]), len(reference["targets"])))
    objects = {asset(item["object_name"]): item for item in reference["candidate_objects"]}
    starts = index_receps(reference["candidate_start_receps"])
    goals = index_receps(reference["candidate_goal_receps"])
    expected = zip(reference["targets"], reference["target_receptacles"],
                   reference["goal_receptacles"], strict=True)
    details = []
    for actual, (target, start, goal) in zip(generated["events"], expected):
        ref = {"object_category": objects[asset(target)]["object_category"],
               "start_receptacle": starts[start[0]]["object_category"],
               "goal_receptacle": goals[goal[0]]["object_category"]}
        predicted = {key: actual[key] for key in ref}
        right = []
        for key, value in ref.items():
            matched = normalize(actual[key]) == normalize(value)
            counts[f"{key}_matches"] += int(matched)
            right.append(matched)
        counts["all_three_match"] += int(all(right))
        details.append({"predicted": predicted, "reference": ref})
    return dict(counts), details


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    official = {}
    if args.reference:
        with gzip.open(args.reference, "rt") as handle:
            official = {str(episode["episode_id"]): episode
                        for episode in json.load(handle)["episodes"]}
    report = []
    for path in args.records:
        episode, = json.loads(path.read_text())["episodes"]
        validate(episode)
        row = {"record": str(path), "episode_id": episode["episode_id"],
               "format_ok": True, "events": len(episode["events"])}
        if args.reference:
            row["by_transfer_order"], row["pairs"] = compare(
                episode, official[str(episode["episode_id"])])
        report.append(row)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
