"""
case1_navsim/experiments/exp1_add_ie_v2.py

Experiment 1: adds the secondary evaluator IE v2 (pre-registration v3) to key.json, before any rating is analysed.
IE v2 = the same v1 safety exam (common exam of frozen__navtest_full_common__v1) scored on the progress-gated store
goal_exam_full_v2 with the gate-aware calibration navtest_full_logsplit_v2_cal_gate_v1. The scene-level score is
computed exactly as viz_ie_report_cards.Scores does for IE v1 (mean over the exam metrics of the per-scene mean
percentile); a scene the gate rejects is NaN (= abstains).

Writes scores["ie_v2"]["safety"][plan] for every study scene into key.json (gold pairs are never scored), plus
scene_scores_ie_v2.npz. The new hashes go to prereg_hashes.json under "amendment_ie_v2"; the v3 hashes are kept.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/exp1_add_ie_v2.py
"""

from __future__ import annotations

import hashlib
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT, STAGE1_DIR  # noqa: E402

from case1_navsim.experiments.viz_ie_report_cards import EXAM, METRICS  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402
from independent_examiner.stage8_scoring.robustness import normalized_items  # noqa: E402

R = RESULTS_ROOT
OUT = R / "exp1_external_validity"
STORE = R / "goal_exam_full_v2"
CALIBRATION = "navtest_full_logsplit_v2_cal_gate_v1"
GATE = yaml.safe_load(open(STAGE1_DIR / "v2" / "progress_gate.yaml"))


def scene_ie_v2(store_dir: Path, sources) -> tuple:
    """(tokens, {source: per-scene IE v2 safety score}) for one store."""
    with np.load(store_dir / "inputs" / "trajectories" / "human.npz") as z:
        tokens = [str(t) for t in z["tokens"]]
    store = EvidenceStore(store_dir, tokens=tokens)
    store.gate = GATE  # explicit, independent of IE_CONFIG
    calib = FrozenCalibration.load(CALIBRATION)
    common = json.load(open(EXAM / "safety" / "ExamSpecification_diffusiondrive.json"))["common_exam"]
    out = {}
    for s in sources:
        per_metric = {}
        for it in normalized_items(store, calib, {"goal": "safety", "planner": s, "common_exam": common}):
            per_metric.setdefault(it["metric"], []).append(it["values"])
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            metric = {m: 100 * np.nanmean(np.stack(v), axis=0) for m, v in per_metric.items()}
            out[s] = np.nanmean(np.stack([metric[m] for m, _, _ in METRICS["safety"] if m in metric]), axis=0)
    return tokens, out


def main() -> None:
    key_path = OUT / "key.json"
    key = json.load(open(key_path))
    planners = sorted({p for e in key["scenes"].values() for p in e["plans"].values()})
    tokens, ie = scene_ie_v2(STORE, planners)
    idx = {t: i for i, t in enumerate(tokens)}
    for e in key["scenes"].values():
        i = idx[e["token"]]
        e["scores"]["ie_v2"] = {"safety": {pid: float(ie[p][i]) for pid, p in e["plans"].items()}}
    np.savez(OUT / "scene_scores_ie_v2.npz", tokens=np.array(tokens), planners=np.array(planners),
             safety=np.stack([ie[p] for p in planners]))

    key["design"] = key["design"] + ("\n\nie_v2 (secondary, added before any analysis): the v1 safety exam on the "
                                     f"progress-gated store, calibration {CALIBRATION}; NaN = gated out (abstains).")
    json.dump(key, open(key_path, "w"), indent=1)

    hp = OUT / "prereg_hashes.json"
    h = json.load(open(hp))
    rel = lambda f: str(f.resolve().relative_to(REPO_ROOT))  # noqa: E731
    h["amendment_ie_v2"] = {"written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "sha256": {rel(f): hashlib.sha256(f.read_bytes()).hexdigest()
                                       for f in (key_path, OUT / "scene_scores_ie_v2.npz", Path(__file__))}}
    json.dump(h, open(hp, "w"), indent=1)
    n = sum(np.isnan(v) for e in key["scenes"].values() for v in e["scores"]["ie_v2"]["safety"].values())
    print(f"[exp1] ie_v2 added: {len(key['scenes'])} scenes, {n} gated-out plans of {3 * len(key['scenes'])}")


if __name__ == "__main__":
    main()
