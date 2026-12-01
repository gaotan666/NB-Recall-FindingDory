"""Verify the frozen Submission 4 predictions and recorded HL-SR."""

import hashlib
import json
from pathlib import Path


RESULTS = Path(__file__).resolve().parents[1] / "results/submission4"


def read(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def sha256(name):
    return hashlib.sha256((RESULTS / name).read_bytes()).hexdigest()


def verify():
    predictions = read("predictions.json")
    summary = read("hlsr_summary.json")
    manifest = read("prediction_manifest.json")
    assert manifest["offline_prediction_sha256"] == sha256("predictions.json")
    assert summary["manifest_sha256"] == sha256("prediction_manifest.json")

    episodes = manifest["episodes"]
    assert len(episodes) == summary["completed_episodes"] == 100
    rows = summary["results"]
    assert len(rows) == len(predictions) == 5866
    assert {row["question_id"] for row in rows} == predictions.keys()

    successes = 0
    for row in rows:
        item = episodes[row["episode"]][row["task_id"]]
        assert item["question_id"] == row["question_id"]
        selected = predictions[row["question_id"]]["frames"] or [-1]
        assert selected == item["frame_indices"] == row["sampled_frame_indices"]
        successes += bool(row["high_level_goal_success"])

    assert successes == summary["overall"]["successes"] == 3630
    offline = read("offline_score.json")["video_replacement"]
    print(f"100 episodes, {len(rows)} tasks")
    print(f"HL-SR: {successes}/{len(rows)} = {successes/len(rows):.2%}")
    print(f"Recorded offline score: {offline['hit']}/{offline['total']} = {offline['percent']:.2f}%")


if __name__ == "__main__":
    verify()
