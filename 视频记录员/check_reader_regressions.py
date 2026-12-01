"""Compare the same questions before and after training."""

import argparse
import ast
import collections
import json
from pathlib import Path

from score_offline import hit, load_labels
from submission3_video_metadata import atomic_json


def summarize(baseline, candidate, labels, allow_expanded_routing=False):
    by_category = collections.defaultdict(collections.Counter)
    fixed, regressed = [], []
    old_hits = new_hits = changed = 0
    for qid, new in candidate.items():
        old = baseline[qid]
        row = labels[qid]
        if new["question"] != old["question"] or new["question"] != row["question"]:
            raise ValueError(f"Mismatched question {qid}")
        if new["original_branch"] != old["original_branch"]:
            raise ValueError(f"Changed the frozen route for {qid}")
        if old["original_branch"] != "event_graph_decoder" and (
            new["frames"] != old["frames"] or new["decision"] != old["decision"]
        ) and not (allow_expanded_routing and new["source"] == "generated_record"):
            raise ValueError(f"Changed a frozen non-metadata prediction for {qid}")
        expected = row["answer"]
        if isinstance(expected, str):
            expected = ast.literal_eval(expected)
        category = row["low_level_category"]
        unordered = "unordered" in category.lower()
        was_correct = hit(old["frames"], expected, unordered)
        is_correct = hit(new["frames"], expected, unordered)
        old_hits += was_correct
        new_hits += is_correct
        changed += new["frames"] != old["frames"]
        by_category[category]["total"] += 1
        by_category[category]["before_hits"] += was_correct
        by_category[category]["after_hits"] += is_correct
        if is_correct and not was_correct:
            fixed.append(qid)
            by_category[category]["fixed"] += 1
        if was_correct and not is_correct:
            regressed.append(qid)
            by_category[category]["regressed"] += 1
    return {
        "total": len(candidate), "before_hits": old_hits, "after_hits": new_hits,
        "before_percent": round(100 * old_hits / len(candidate), 2),
        "after_percent": round(100 * new_hits / len(candidate), 2),
        "fixed": len(fixed), "regressed": len(regressed), "changed_frames": changed,
        "eligible_to_replace_baseline": bool(fixed and not regressed),
        "fixed_question_ids": fixed, "regressed_question_ids": regressed,
        "by_category": {key: dict(value) for key, value in sorted(by_category.items())},
    }


def fill_abstentions(baseline, candidate):
    result = baseline.copy()
    for qid, old in baseline.items():
        new = candidate[qid]
        if (
            old["original_branch"] == "event_graph_decoder"
            and (not old["frames"] or -1 in old["frames"])
            and new["source"] == "generated_record" and new["decision"] == "ANSWER"
            and new["frames"] and -1 not in new["frames"]
        ):
            result[qid] = new
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-subset", action="store_true")
    parser.add_argument("--allow-expanded-routing", action="store_true")
    parser.add_argument("--fill-abstentions", type=Path)
    args = parser.parse_args()
    baseline = json.loads(args.baseline.read_text())
    candidate = json.loads(args.candidate.read_text())
    if not candidate or not candidate.keys() <= baseline.keys():
        raise ValueError("Unexpected question IDs")
    if not args.allow_subset and (len(baseline) != 5866 or candidate.keys() != baseline.keys()):
        raise ValueError("Expected the same 5,866 questions")
    labels = load_labels()
    report = {"continued_reader": summarize(baseline, candidate, labels, args.allow_expanded_routing)}
    if args.fill_abstentions:
        if candidate.keys() != baseline.keys():
            raise ValueError("The abstention fallback requires the full question set")
        filled = fill_abstentions(baseline, candidate)
        paired = summarize(baseline, filled, labels)
        if paired["regressed"]:
            raise ValueError("Filling abstentions changed a previously correct answer")
        atomic_json(args.fill_abstentions, filled)
        report["fill_abstentions_only"] = paired
    atomic_json(args.out, report)
    for mode, row in report.items():
        print(f"{mode}: {row['before_hits']} -> {row['after_hits']}/{row['total']}, "
              f"fixed={row['fixed']}, regressed={row['regressed']}", flush=True)


if __name__ == "__main__":
    main()
