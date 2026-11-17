"""
case1_navsim/experiments/exp1_add_ie_v3.py

Experiment 1, amendment v5 (2026-11-02, before session 3 is rated): adds the evaluator IE v3 to key.json.
IE v3 = the group exam of the scene's own 3 rated planners (case1_navsim/experiments/ie_v3_groups.py: v1 bank +
road_departure_depth, composed for exactly those 3 planners, frozen grp3__<a>__<b>__<c> v1), scored on the store
goal_exam_full_v3 with calibration navtest_full_logsplit_v2_cal_v1_road. Scene score as for IE v1 (mean over the
exam metrics of the per-scene percentile; NaN = abstains).

Writes scores["ie_v3"]["safety"][plan] and scenes[*]["ie_v3_exam"] into key.json, plus scene_scores_ie_v3.json.
New hashes go to prereg_hashes.json under "amendment_v5_ie_v3".

Usage:
    PYTHONPATH=. python case1_navsim/experiments/exp1_add_ie_v3.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments.ie_v3_groups import CALIBRATION, STORE, group_exam, group_name, scene_scores  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402

OUT = RESULTS_ROOT / "exp1_external_validity"


def main() -> None:
    key_path = OUT / "key.json"
    key = json.load(open(key_path))
    if any("ie_v3" in e["scores"] for e in key["scenes"].values()):
        sys.exit("key.json already has ie_v3; amendments are written once")
    store = EvidenceStore(STORE)
    store.gate = None
    calib = FrozenCalibration.load(CALIBRATION)
    idx = {t: i for i, t in enumerate(store.tokens)}
    cache, per_scene_out, missing = {}, {}, []
    for sid, e in sorted(key["scenes"].items()):
        g = tuple(sorted(e["plans"].values()))
        if g not in cache:
            ex = group_exam(g)
            if ex is None:
                missing.append(group_name(g))
                cache[g] = None
            else:
                common = ex[0]
                cache[g] = (common, {p: scene_scores(store, calib, p, common) for p in g})
        if cache[g] is None:
            continue
        common, sc = cache[g]
        i = idx[e["token"]]
        e["scores"]["ie_v3"] = {"safety": {pid: float(sc[p][i]) for pid, p in e["plans"].items()}}
        e["ie_v3_exam"] = {"group": group_name(g), "metrics": [s["metric"] for s in common]}
        per_scene_out[sid] = e["scores"]["ie_v3"]["safety"]
    if missing:
        sys.exit(f"group exams not frozen yet: {sorted(set(missing))}")
    (OUT / "scene_scores_ie_v3.json").write_text(json.dumps(per_scene_out, indent=1))
    key["design"] = key["design"] + ("\n\nie_v3 (amendment v5, 2026-11-02, before session 3): the scene's own 3-planner group exam "
                                     f"(v1 bank + road_departure_depth), store {STORE.name}, calibration {CALIBRATION}; NaN = abstains.")
    json.dump(key, open(key_path, "w"), indent=1)

    hp = OUT / "prereg_hashes.json"
    h = json.load(open(hp))
    rel = lambda f: str(f.resolve().relative_to(REPO_ROOT))  # noqa: E731
    files = [key_path, OUT / "scene_scores_ie_v3.json", Path(__file__), REPO_ROOT / "case1_navsim/experiments/ie_v3_groups.py",
             REPO_ROOT / "case1_navsim/experiments/exp1_external_validity_analysis.py", OUT / "PREREGISTRATION.md"]
    h["amendment_v5_ie_v3"] = {"written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               "group_manifests": {g: json.load(open(RESULTS_ROOT / "goal_exam" / "frozen_exams" / g / "v1.json"))["sha256"]
                                                   for g in sorted({e["ie_v3_exam"]["group"] for e in key["scenes"].values()})},
                               "sha256": {rel(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    json.dump(h, open(hp, "w"), indent=1)
    n = sum(np.isnan(v) for e in key["scenes"].values() for v in e["scores"]["ie_v3"]["safety"].values())
    print(f"[exp1] ie_v3 added: {len(key['scenes'])} scenes, {len(set(e['ie_v3_exam']['group'] for e in key['scenes'].values()))} group exams, "
          f"{n} abstaining plans of {3 * len(key['scenes'])}")


if __name__ == "__main__":
    main()
