"""
case1_navsim/dataset/check_navtest_full_sensors.py

Verifies that every official navtest scene has the sensor files TransfuserAgent
reads (current frame: all 8 cameras + merged LiDAR), and that the full-navtest
metric cache covers every token. Exits non-zero on any gap.
"""

from __future__ import annotations

import json
import os
import pickle
import sys
from pathlib import Path

from omegaconf import OmegaConf

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    root = os.environ["NAVSIM_DEVKIT_ROOT"]
    data = Path(os.environ["OPENSCENE_DATA_ROOT"])
    cfg = OmegaConf.load(f"{root}/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
    tokens = set(cfg.tokens)
    blobs = data / "sensor_blobs" / "test"
    missing = {}
    checked = 0
    for log in cfg.log_names:
        for fr in pickle.load(open(data / "navsim_logs" / "test" / f"{log}.pkl", "rb")):
            if fr["token"] not in tokens:
                continue
            checked += 1
            paths = [c["data_path"] for c in fr["cams"].values()] + [fr["lidar_path"]]
            gone = [p for p in paths if not (blobs / p).exists()]
            if gone:
                missing[fr["token"]] = gone
    cache = Path(os.environ["NAVSIM_EXP_ROOT"]) / "metric_cache_navtest_full"
    cached = {p.parent.name for p in cache.glob("*/*/*/metric_cache.pkl")}
    report = {
        "navtest_tokens": len(tokens),
        "checked_scenes": checked,
        "scenes_missing_sensor_files": len(missing),
        "example_missing": dict(list(missing.items())[:3]),
        "metric_cache_scenes": len(cached),
        "tokens_missing_metric_cache": len(tokens - cached),
    }
    out = Path(__file__).resolve().parent / "coverage_check.json"
    out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    sys.exit(0 if not missing and not (tokens - cached) else 1)


if __name__ == "__main__":
    main()
