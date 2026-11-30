"""Aggregate the official simulator HL-SR run for the event-graph method."""
import collections
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "reports/stage_c_validation_689_framepack/hlsr_official"
OUT = ROOT / "reports/event_graph_decoder/hlsr_official_summary.json"

records = []
missing = []
for episode in range(1, 101):
    path = SOURCE / f"ep_{episode}.json"
    if not path.exists():
        missing.append(episode)
        continue
    records.extend(json.loads(path.read_text())["results"])


def summarize(rows):
    successes = sum(bool(row["high_level_goal_success"]) for row in rows)
    return {"tasks": len(rows), "successes": successes,
            "hlsr": successes / len(rows) if rows else None}


by_high = collections.defaultdict(list)
by_low = collections.defaultdict(list)
for row in records:
    by_high[row["category"]].append(row)
    by_low[row["low_level_category"]].append(row)
report = {
    "metric": "official FindingDory High-Level Success Rate (HL-SR)",
    "method": "NB-Recall interaction event graph",
    "completed_episodes": 100 - len(missing),
    "missing_episodes": missing,
    "overall": summarize(records),
    "high_level_categories": {key: summarize(value) for key, value in sorted(by_high.items())},
    "low_level_categories": {key: summarize(value) for key, value in sorted(by_low.items())},
    "results": records,
}
OUT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
print(json.dumps({
    "completed_episodes": report["completed_episodes"],
    "missing_episodes": missing,
    "overall": report["overall"],
    "low_level_categories": report["low_level_categories"],
}, ensure_ascii=False, indent=2))
