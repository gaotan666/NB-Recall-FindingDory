"""Score frozen predictions against FindingDory frame labels, one frame per goal."""

import argparse
import ast
import collections
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
TABLE = PROJECT / "data/findingdory-subsampled-96/data/validation-00000-of-00001.parquet"
ARCHIVE = PROJECT / "reports"


def hit(frames, gold, unordered):
    if not frames or -1 in frames or len(frames) != len(gold):
        return False
    if not unordered:
        return all(frame in group for frame, group in zip(frames, gold, strict=True))
    def assign(index, used):
        if index == len(frames):
            return True
        return any(j not in used and frames[index] in group and assign(index+1, used | {j})
                   for j, group in enumerate(gold))
    return assign(0, set())


def load_labels():
    rows = pq.read_table(TABLE, columns=["ep_id", "question", "answer", "low_level_category"]).to_pylist()
    counts = collections.Counter()
    indexed = {}
    for row in rows:
        episode = row["ep_id"]
        indexed[f"{episode}:{counts[episode]}"] = row
        counts[episode] += 1
    return indexed


def score(rows, frames_by_question, ids):
    hits = 0
    for key in ids:
        gold = rows[key]["answer"]
        if isinstance(gold, str):
            gold = ast.literal_eval(gold)
        hits += hit(frames_by_question[key], gold, "unordered" in rows[key]["low_level_category"].lower())
    return {"hit": hits, "total": len(ids), "percent": round(100 * hits / len(ids), 2) if ids else None}


def archive_frames(path):
    payload = json.loads(path.read_text())
    return {row["question_id"]: row["frame_indices"]
            for episode in payload["episodes"].values() for row in episode.values()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction", required=True, type=Path)
    parser.add_argument("--sft", nargs="*", type=Path, default=[])
    parser.add_argument("--replacement-only", action="store_true")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    predictions = json.loads(args.prediction.read_text())
    rows = load_labels()
    if any(rows[key]["question"] != row["question"] for key, row in predictions.items()):
        raise ValueError("Question and answer table are misaligned")
    selected = {key: value["frames"] for key, value in predictions.items()}
    fallback = archive_frames(ARCHIVE / "event_clock_hybrid/hlsr_event_clock_predictions.json")
    ids = set(predictions)
    episodes = sorted({key.split(":")[0] for key in ids}, key=lambda name: int(name[3:]))
    routed = {key for key, value in predictions.items() if value["source"] == "generated_record"}
    report = {"scope": "offline all goals hit, one selected frame per goal",
              "episodes": episodes,
              "generated_record_questions": len(routed),
              "changed_frames": sum(selected[key] != fallback[key] for key in routed),
              "video_replacement": score(rows, selected, ids),
              "by_episode": {episode: score(rows, selected, {key for key in ids
                                                            if key.startswith(episode + ":")})
                             for episode in episodes},
              "no_graph_control": score(rows, fallback, ids),
              "on_routed_questions": {label: score(rows, values, routed) for label, values in
                                      (("video_replacement", selected), ("no_graph_control", fallback))}}
    if not args.replacement_only:
        official = archive_frames(ARCHIVE / "event_graph_decoder/hlsr_predictions.json")
        report["submission3_official_metadata"] = score(rows, official, ids)
        report["on_routed_questions"]["submission3_official_metadata"] = score(rows, official, routed)
    if args.sft:
        sft = {}
        for path in args.sft:
            with path.open() as handle:
                for row in map(json.loads, handle):
                    key = row["question_id"]
                    if key in sft:
                        raise ValueError(f"Duplicate SFT prediction for {key}")
                    sft[key] = [group[0] for group in row["groups"]] if all(row["groups"]) else []
        paired = ids & sft.keys()
        complete = {key.split(":")[0] for key in ids
                    if all(q in paired for q in ids if q.split(":")[0] == key.split(":")[0])}
        matched = {key for key in paired if key.split(":")[0] in complete}
        report["qwen_sft_comparison"] = {
            "episodes_complete": sorted(complete), "pending_questions": len(ids - paired),
            "qwen_sft": score(rows, sft, matched), "video_replacement": score(rows, selected, matched),
            "all_selected_episodes_complete": ids <= paired,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
