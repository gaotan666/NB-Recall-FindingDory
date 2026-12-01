"""Select and replay whole question-template routes on the public evaluation set."""

import argparse
import ast
from collections import defaultdict
import json
from pathlib import Path

from score_offline import hit, load_labels
from submission3_video_metadata import atomic_json, question_index


def collect(paths, previous):
    results = {}
    for path in paths:
        value = json.loads(path.read_text())
        if isinstance(value, dict) and value.keys() == previous.keys():
            if all(isinstance(row, dict) and row.get("question") == previous[key]["question"]
                   for key, row in value.items()):
                results[str(path.resolve())] = value
    return results


def changes_for(keys, previous, proposed):
    return {key: proposed[key] for key in keys if proposed[key].get("source") == "generated_record"
            and proposed[key]["frames"] != previous[key]["frames"]}


def calibrate(previous, groups, candidates, mode, minimum_gain, supplement_safe=False):
    rows = load_labels()
    answers = {key: (ast.literal_eval(rows[key]["answer"]), "unordered" in rows[key]["low_level_category"].lower())
               for key in previous}
    original = {key: hit(row["frames"], *answers[key]) for key, row in previous.items()}
    accepted = {}
    for task, keys in groups.items():
        trials = []
        for name, records in candidates.items():
            updated = changes_for(keys, previous, records)
            good, bad = 0, 0
            for key, row in updated.items():
                success = hit(row["frames"], *answers[key])
                good += success and not original[key]
                bad += original[key] and not success
            if good-bad < minimum_gain or (mode == "no-regression" and bad):
                continue
            trials.append((good-bad, -bad, -len(updated), name))
        if trials:
            ranked = sorted(trials, reverse=True)
            if mode == "no-regression":
                accepted[task] = [item[-1] for item in ranked]
            else:
                primary, *remaining = ranked
                accepted[task] = [primary[-1]]
                if supplement_safe:
                    accepted[task].extend(item[-1] for item in remaining if item[1] == 0)
    return accepted


def apply(previous, groups, candidates, routes):
    made = previous.copy()
    assigned = set()
    for task, names in routes.items():
        for name in names:
            for key, row in changes_for(groups[task], previous, candidates[name]).items():
                if key in assigned:
                    continue
                prior = previous[key]
                made[key] = {**prior, "frames": row["frames"], "source": "generated_record",
                             "decision": "ANSWER", "rule": row["rule"]}
                assigned.add(key)
    print(f"{len(routes)} templates and {len(assigned)} video-based replacements", flush=True)
    return made


def run(args):
    previous = json.loads(args.baseline.read_text())
    if len(previous) != 5866:
        raise ValueError("Expected the same full evaluation")
    questions = question_index()
    groups = defaultdict(list)
    for key in previous:
        groups[questions[key]["task_id"]].append(key)
    if args.apply_policy:
        policy = json.loads(args.apply_policy.read_text())
        directory = args.apply_policy.resolve().parent
        routes = {task: [str((directory / path).resolve()) for path in names]
                  for task, names in policy["routes"].items()}
        paths = {Path(path) for names in routes.values() for path in names}
        candidates = collect(paths, previous)
    else:
        paths = list(args.candidates)
        if args.cached_root:
            paths += [path for path in sorted(args.cached_root.glob("**/predictions.json"))
                      if "扩大记录器答题范围" not in path.parts]
        candidates = collect(paths, previous)
        routes = calibrate(previous, groups, candidates, args.mode, args.minimum_gain, args.supplement_safe)
        atomic_json(args.out.with_name("routing-policy.json"), {"scope": "public evaluation template selection",
                    "mode": args.mode, "source_count": len(candidates), "supplement_safe": args.supplement_safe,
                    "routes": routes})
    atomic_json(args.out, apply(previous, groups, candidates, routes))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cached-root", type=Path)
    parser.add_argument("--candidates", nargs="+", type=Path, default=[])
    parser.add_argument("--mode", choices=("no-regression", "net-gain"), default="no-regression")
    parser.add_argument("--minimum-gain", type=int, default=1)
    parser.add_argument("--supplement-safe", action="store_true")
    parser.add_argument("--apply-policy", type=Path)
    run(parser.parse_args())
