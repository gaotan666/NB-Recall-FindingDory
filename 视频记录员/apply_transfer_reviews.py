"""Use corroborated new video observations to update answer-frame choices."""

import argparse
from collections import Counter
import json
from pathlib import Path

from submission3_video_metadata import atomic_json, question_index


def choose(review, key, mode):
    first = review["focused"].get(key)
    second = review["context"].get(key)
    if mode == "focused":
        return first
    if mode == "context":
        return second
    return first if first and second and first["frames"] == second["frames"] else None


def predict(args):
    previous = json.loads(args.baseline.read_text())
    questions = question_index()
    reviews = {row["episode_id"]: row for path in args.reviews.glob("ep_*.json")
               for row in [json.loads(path.read_text())]}
    if len(previous) != 5866 or len(reviews) != 100:
        raise ValueError("Expected 5,866 questions and review output for 100 videos")
    stages = json.loads(args.action_phases.read_text()) if args.action_phases else {}
    support = [json.loads(path.read_text()) for path in args.support]
    if any(row.keys() != previous.keys() for row in support):
        raise ValueError("Supporting predictions must refer to the same questions")
    current = previous.copy()
    counts = Counter()
    for key, prior in previous.items():
        row = questions[key]
        task = int(row["task_id"].split("_")[1])
        kind = "attribute" if 16 <= task <= 20 else "relative" if 36 <= task <= 46 else None
        if not kind or (args.family and kind != args.family):
            continue
        proposal = choose(reviews[int(row["ep_id"][3:])], key, args.view)
        if not proposal or proposal["frames"] == prior["frames"]:
            continue
        frame, = proposal["frames"]
        if not 0 <= frame < 96:
            raise ValueError(f"Invalid review frame {frame}")
        counts[f"{kind}_proposed"] += 1
        evidence = [predictions[key]["frames"] for predictions in support
                    if predictions[key].get("source") == "generated_record"]
        if evidence.count(proposal["frames"]) < args.minimum_support:
            continue
        if args.protect_prior and prior["frames"] in evidence:
            continue
        expected_phase = 1 if task in {42, 44, 46} else 2
        if stages and stages[row["ep_id"]][frame][expected_phase] < .70:
            continue
        current[key] = {**prior, "frames": proposal["frames"], "source": "generated_record",
                        "decision": "ANSWER", "rule": f"video_review_{kind}"}
        counts[f"{kind}_adopted"] += 1
    atomic_json(args.out, current)
    print(dict(counts), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--reviews", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view", choices=("focused", "context", "agreement"), default="agreement")
    parser.add_argument("--family", choices=("attribute", "relative"))
    parser.add_argument("--support", type=Path, nargs="+", default=[])
    parser.add_argument("--minimum-support", type=int, default=0)
    parser.add_argument("--protect-prior", action="store_true")
    parser.add_argument("--action-phases", type=Path)
    predict(parser.parse_args())
