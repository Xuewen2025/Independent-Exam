"""
independent_examiner/stage5_calibration/build_reference_calibration.py

Builds -- ONCE -- the frozen reference calibration used by Stage 11
normalization (see goal_exam/evaluator/normalizer.py). Refuses to
overwrite an existing calibration id: publishing a benchmark freezes its
scale; changing it requires a new id.

Usage:
    PYTHONPATH=. python independent_examiner/stage5_calibration/build_reference_calibration.py \\
        --split navtest_full --scene-split navtest_full_logsplit_v2 --calibration-id navtest_full_logsplit_v2_cal_v1
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import (  # noqa: E402
    CALIBRATION_VERSION,
    REFERENCE_DIR,
    REFERENCE_SOURCES,
    bank_entry_hash,
)
from independent_examiner.registry import goal_exam_results_dir, load_bank, load_goals, load_scene_split, scenario_families, split_tokens  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["navtest", "navtest_full"], default="navtest")
    parser.add_argument("--scene-split", default=None, help="frozen log split id; only its CALIBRATION side is used (required for navtest_full)")
    parser.add_argument("--calibration-id", required=True)
    parser.add_argument("--min-family-samples", type=int, default=50)
    args = parser.parse_args()

    path = REFERENCE_DIR / f"{args.calibration_id}.json"
    if path.exists():
        sys.exit(f"refusing to overwrite frozen calibration {path}; choose a new --calibration-id")

    results = goal_exam_results_dir(args.split)
    scene_split = None
    if args.split == "navtest_full" and not args.scene_split:
        sys.exit("--scene-split is required for navtest_full (calibration must not see evaluation logs)")
    if args.scene_split:
        scene_split = load_scene_split(args.scene_split)
        all_tokens = EvidenceStore(results).all_tokens
        store = EvidenceStore(results, tokens=split_tokens(args.scene_split, "calibration", all_tokens))
    else:
        store = EvidenceStore(results)
    missing = set(REFERENCE_SOURCES) - set(store.sources())
    if missing:
        sys.exit(f"reference sources missing evidence: {sorted(missing)}")

    metrics = {}
    for goal in load_goals():
        families = scenario_families(goal)
        for item in load_bank(goal):
            if not item.implemented:
                continue
            per_source = [store.values(s)[item.metric_name] for s in REFERENCE_SOURCES]
            entry = {
                "goal": goal,
                "direction": item.direction,
                "bank_entry_sha256": bank_entry_hash(item),
                "global": np.sort(np.concatenate([v[np.isfinite(v)] for v in per_source])).tolist(),
                "families": {},
            }
            for fam in families:
                mask = store.family_mask(goal, fam)
                vals = np.concatenate([v[mask & np.isfinite(v)] for v in per_source])
                entry["families"][fam] = np.sort(vals).tolist()
            metrics[item.metric_name] = entry

    evidence_sha = {
        s: hashlib.sha256((results / "evidence" / f"{s}.csv").read_bytes()).hexdigest() for s in REFERENCE_SOURCES
    }
    data = {
        "calibration_version": CALIBRATION_VERSION,
        "calibration_id": args.calibration_id,
        "frozen": True,
        "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "reference_sources": list(REFERENCE_SOURCES),
        "anchor_sources_never_ranked": ["human", "pdm_closed"],
        "scene_set": {
            "split": args.split,
            "number_of_scenes": len(store.tokens),
            "tokens_sha256": hashlib.sha256("\n".join(store.tokens).encode()).hexdigest(),
            "scene_split_id": args.scene_split,
            "scene_split_side": "calibration" if args.scene_split else None,
            "scene_split_logs_sha256": scene_split["logs_sha256"] if scene_split else None,
        },
        "tagger_version": store.tagger_version,
        "min_family_samples": args.min_family_samples,
        "evidence_sha256": evidence_sha,
        "metrics": metrics,
    }
    if store.gate is not None:  # IE v2: reference distributions use gate-passing scenes only; freeze the reference pass rate
        rates = {s: store.pass_rate(s) for s in REFERENCE_SOURCES}
        data["progress_gate"] = {**store.gate, "reference_pass_rates": rates,
                                 "reference_pass_rate": float(np.median(list(rates.values())))}
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f)
    sizes = {m: {f: len(v) for f, v in e["families"].items()} for m, e in metrics.items()}
    print(f"[calibration] wrote frozen {path}")
    print(json.dumps({m: s for m, s in list(sizes.items())[:3]}, indent=1))


if __name__ == "__main__":
    main()
