"""Resume the frozen FindingDory HL-SR run and verify all episode reports."""

import argparse
from collections import Counter, deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time


PROJECT = Path(__file__).resolve().parents[1]
FROZEN = PROJECT / "reports/submission4/HL-SR"
STEP = "6154"
MANIFEST = FROZEN / "prediction_manifest.json"
GPUS = (0, 1, 2)


def read_json(path):
    return json.loads(path.read_text())


def write_json(path, payload):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def verified_report(episode, expected):
    path = RUN / "hlsr_official" / f"ep_{episode}.json"
    if not path.exists():
        return None
    try:
        report = read_json(path)
    except json.JSONDecodeError:
        return None
    results = report["results"]
    if (report["episode"] != f"ep_{episode}" or report["replay_seed"] != 100
            or Path(report["prediction_manifest"]) != MANIFEST
            or report["questions"] != len(expected) or len(results) != len(expected)
            or {row["task_id"] for row in results} != expected.keys()):
        raise ValueError(f"Episode {episode} report does not match the approved run")
    for row in results:
        prediction = expected[row["task_id"]]
        if (row["question_id"] != prediction["question_id"]
                or row["sampled_frame_indices"] != prediction["frame_indices"]):
            raise ValueError(f"Mismatched frame prediction for {row['question_id']}")
    return report


def run_episode(episode, gpu, attempt):
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu),
           "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": f"{PROJECT / 'vendor/findingdory-habitat'}:{PROJECT}"}
    cmd = ["envs/habitat/bin/python", "-u", "scripts/eval_findingdory_hlsr_cached_framepack.py",
           "--step", STEP, "--episode", str(episode), "--seed", "100",
           "--prediction-manifest", str(MANIFEST), "--result-root", str(RUN)]
    if episode == 38:
        cmd.extend(("--alignment-video", "data/sim_replay/validation/ep_38.mp4"))
    with (RUN / "logs" / f"ep_{episode}.parallel-{attempt}.log").open("w") as log:
        return subprocess.Popen(cmd, cwd=PROJECT, env=env, stdout=log, stderr=subprocess.STDOUT)


def counts(rows):
    wins = sum(bool(row["high_level_goal_success"]) for row in rows)
    return {"successes": wins, "tasks": len(rows), "hlsr": wins / len(rows) if rows else None}


def summarize(completed, expected_sha):
    rows = [row for episode in sorted(completed) for row in completed[episode]["results"]]
    assert len(completed) == 100 and len(rows) == len({row["question_id"] for row in rows}) == 5866
    summary = {
        "metric": "FindingDory official simulator High-Level Success Rate (HL-SR)",
        "scope": "local replay of the complete public validation set",
        "manifest_sha256": expected_sha,
        "completed_episodes": len(completed),
        "overall": counts(rows),
        "episode_38": counts(completed[38]["results"]),
        "except_episode_38": counts([row for row in rows if row["episode"] != "ep_38"]),
    }
    for key in ("category", "low_level_category"):
        summary[f"by_{key}"] = {value: counts([row for row in rows if row[key] == value])
                                for value in sorted({row[key] for row in rows})}
    summary["results"] = rows
    write_json(RUN / "hlsr_summary.json", summary)
    print(json.dumps({key: value for key, value in summary.items() if key != "results"}), flush=True)


def monitor(per_gpu):
    approval = read_json(FROZEN / "SIMULATION_APPROVED.json")
    expected_sha = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    if not approval["approved"] or approval["simulation_manifest_sha256"] != expected_sha:
        raise ValueError("Prediction manifest differs from approved input")
    expected = {int(key.removeprefix("ep_")): tasks for key, tasks in read_json(MANIFEST)["episodes"].items()}
    running = {}
    queue = deque(sorted(expected))
    completed, failed = {}, {}
    attempts = Counter()
    while queue or running:
        for episode, (gpu, pid, child, attempt) in list(running.items()):
            alive = child.poll() is None
            if alive:
                continue
            running.pop(episode)
            report = verified_report(episode, expected[episode])
            if report:
                completed[episode] = report
            elif attempt < 3:
                queue.append(episode)
            else:
                failed[episode] = child.returncode
        load = Counter(entry[0] for entry in running.values())
        for gpu in GPUS:
            while queue and load[gpu] < per_gpu:
                episode = queue.popleft()
                report = verified_report(episode, expected[episode])
                if report:
                    completed[episode] = report
                    continue
                attempts[episode] += 1
                child = run_episode(episode, gpu, attempts[episode])
                running[episode] = (gpu, child.pid, child, attempts[episode])
                load[gpu] += 1
        status = {"completed_episodes": len(completed), "failed": failed,
                  "running": {episode: {"gpu": value[0], "pid": value[1]} for episode, value in running.items()},
                  "pending_episodes": len(queue),
                  **counts([row for report in completed.values() for row in report["results"]])}
        write_json(RUN / "status.json", status)
        if queue or running:
            time.sleep(2)
    if failed:
        raise RuntimeError(f"Unfinished episodes after retries: {failed}")
    summarize(completed, expected_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-gpu", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True, help="Separate directory for simulator results")
    args = parser.parse_args()
    RUN = args.out.resolve()
    if RUN.is_relative_to(PROJECT) or args.per_gpu < 1:
        parser.error("Choose an output directory outside the archive and at least one worker per GPU")
    (RUN / "logs").mkdir(parents=True, exist_ok=True)
    monitor(args.per_gpu)
