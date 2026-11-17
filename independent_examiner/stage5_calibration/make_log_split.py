"""
independent_examiner/stage5_calibration/make_log_split.py

Creates -- once -- a fixed, log-level split of full navtest into a
CALIBRATION/DESIGN half (reference distribution, metric/tagger design
iterations) and an EVALUATION half (the only scenes whose scores are
reported). No log contributes scenes to both halves. The logs already
looked at while designing metrics/tagger (case1_navsim/dataset/navsim_v1_1.yaml ->
general_eval.log_names, the earlier 630-scene set) are forced into the
CALIBRATION half, so the evaluation half is genuinely unseen. The remaining
logs are shuffled
with a fixed seed, then assigned greedily (largest first) to whichever half
currently has fewer scenes, so both halves hold ~50% of the scenes.
Refuses to overwrite an existing split file.

Usage:
    PYTHONPATH=. python independent_examiner/stage5_calibration/make_log_split.py --split-id navtest_full_logsplit_v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import TOKEN_LOG_MAP  # noqa: E402
MAP = TOKEN_LOG_MAP
SPLIT_DIR = Path(__file__).resolve().parent / "scene_splits"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-id", required=True)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    path = SPLIT_DIR / f"{args.split_id}.yaml"
    if path.exists():
        sys.exit(f"refusing to overwrite frozen scene split {path}")

    per_log = json.load(open(MAP))["scenes_per_log"]
    with open(REPO_ROOT / "case1_navsim" / "dataset" / "navsim_v1_1.yaml") as f:
        design_logs = sorted(yaml.safe_load(f)["general_eval"]["log_names"])
    missing = set(design_logs) - set(per_log)
    if missing:
        sys.exit(f"design logs not in navtest: {sorted(missing)}")
    logs = sorted(set(per_log) - set(design_logs))
    random.Random(args.seed).shuffle(logs)
    logs.sort(key=lambda l: -per_log[l])  # stable: ties keep the seeded order
    halves = {"calibration": list(design_logs), "evaluation": []}
    count = {"calibration": sum(per_log[l] for l in design_logs), "evaluation": 0}
    for log in logs:
        side = min(count, key=lambda k: (count[k], k))
        halves[side].append(log)
        count[side] += per_log[log]

    data = {
        "split_id": args.split_id,
        "frozen": True,
        "unit": "log",
        "seed": args.seed,
        "source": "official navtest (136 logs, 12146 scenes)",
        "purpose": {
            "calibration": "reference distribution + all metric/tagger design iterations",
            "evaluation": "held out; the only scenes whose goal scores are reported",
        },
        "design_logs_forced_into_calibration": design_logs,
        "number_of_scenes": count,
        "number_of_logs": {k: len(v) for k, v in halves.items()},
        "logs": {k: sorted(v) for k, v in halves.items()},
    }
    data["logs_sha256"] = hashlib.sha256(json.dumps(data["logs"], sort_keys=True).encode()).hexdigest()
    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(data, f, sort_keys=False)
    print(f"wrote {path}: scenes {count}, logs {data['number_of_logs']}")


if __name__ == "__main__":
    main()
