"""
case1_navsim/experiments/exp1_add_ie_v7.py

Experiment 1, amendment v7 (2026-11-12, after session 3 and before session 4 is rated; user decision): adds the evaluator
ie_v7 to key.json.
ie_v7 = ie_v6 with collision as a MANDATORY gate of the safety exam:
  - collision is IE's own check, independent of PDMS code: at_fault_collision of the plan's executed trajectory
    (independent_examiner/stage4_evidence/metrics/safety/collision.py, values in <store>/collision/<planner>.csv);
  - per plan, in the pair exam of ie_v6 (frozen pair__<a>__<b> v1, unchanged):  S_v7 = 0 if the plan collides, else S_v6;
    a colliding plan scores 0 even where S_v6 is NaN; a non-colliding plan with S_v6 NaN abstains as in v6;
  - pair_diff["ie_v7"]["safety"][ab] = S_v7_A - S_v7_B (both collide -> 0 = tie);
  - per-plan scene score (take-over AUC, planner-level tau): within-scene Copeland ranking from the 3 pairwise ie_v7
    results, exactly as ie_v6 (200 x points + mean pairwise margin).
Every stored ie_v6 pair difference is recomputed from the frozen pair exams and checked before the gate is applied.
Writes scores["ie_v7"], pair_diff["ie_v7"], ie_v7_collision into key.json, plus scene_scores_ie_v7.json.
New hashes go to prereg_hashes.json under "amendment_v7_ie_v7_collision_gate". ie_v6 stays the H5 evaluator.

Usage:
    PYTHONPATH=. python case1_navsim/experiments/exp1_add_ie_v7.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments.ie_v3_groups import CALIBRATION, STORE  # noqa: E402
from case1_navsim.experiments.ie_v6_pairs import copeland, pair_exam, pair_name, scene_scores  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import FrozenCalibration  # noqa: E402

OUT = RESULTS_ROOT / "exp1_external_validity"
COLLISION = STORE / "collision"


def gated(s6: float, collides: bool) -> float:
    return 0.0 if collides else s6


def main() -> None:
    key_path = OUT / "key.json"
    key = json.load(open(key_path))
    if any("ie_v7" in e["scores"] for e in key["scenes"].values()):
        sys.exit("key.json already has ie_v7; amendments are written once")
    store = EvidenceStore(STORE)
    store.gate = None
    calib = FrozenCalibration.load(CALIBRATION)
    idx = {t: i for i, t in enumerate(store.tokens)}
    col = {}
    cache, per_scene_out = {}, {}
    for sid, e in sorted(key["scenes"].items()):
        i, tok = idx[e["token"]], e["token"]
        coll = {}
        for c, p in e["plans"].items():
            if p not in col:
                col[p] = pd.read_csv(COLLISION / f"{p}.csv").set_index("scene_token")["at_fault_collision"]
            coll[c] = bool(col[p][tok] == 1)
        diffs = {}
        for ca, cb in combinations(sorted(e["plans"]), 2):
            pa, pb = e["plans"][ca], e["plans"][cb]
            pk = tuple(sorted((pa, pb)))
            if pk not in cache:
                ex = pair_exam(pk)
                assert ex is not None, pair_name(pk)
                cache[pk] = {p: scene_scores(store, calib, p, ex[0]) for p in pk}
            s6a, s6b = float(cache[pk][pa][i]), float(cache[pk][pb][i])
            stored = e["pair_diff"]["ie_v6"]["safety"][ca + cb]
            assert (np.isnan(stored) and np.isnan(s6a - s6b)) or np.isclose(stored, s6a - s6b), (sid, ca + cb, stored, s6a - s6b)
            diffs[ca + cb] = float(gated(s6a, coll[ca]) - gated(s6b, coll[cb]))
        res = {(k[0], k[1]): ((0.5 if not np.isfinite(d) or d == 0 else float(d > 0)), d) for k, d in diffs.items()}
        cp = copeland(sorted(e["plans"]), res)
        abstain = {c: all(not np.isfinite(d) for k, d in diffs.items() if c in k) for c in e["plans"]}
        e["scores"]["ie_v7"] = {"safety": {c: (float("nan") if abstain[c] else 200 * cp[c][0] + cp[c][1]) for c in e["plans"]}}
        e.setdefault("pair_diff", {})["ie_v7"] = {"safety": diffs}
        e["ie_v7_collision"] = coll
        per_scene_out[sid] = {"plan_score": e["scores"]["ie_v7"]["safety"], "pair_diff": diffs, "collision": coll}
    (OUT / "scene_scores_ie_v7.json").write_text(json.dumps(per_scene_out, indent=1))
    key["design"] = key["design"] + ("\n\nie_v7 (amendment v7, 2026-11-12, after session 3, before session 4): ie_v6 with collision as a "
                                     "mandatory gate; S_v7 = 0 if IE's own at_fault_collision of the plan is 1, else S_v6 in the pair "
                                     f"exam; collision values {COLLISION.relative_to(RESULTS_ROOT)}; per-plan score = within-scene Copeland "
                                     "ranking from the 3 pairwise results.")
    json.dump(key, open(key_path, "w"), indent=1)

    hp = OUT / "prereg_hashes.json"
    h = json.load(open(hp))
    rel = lambda f: str(f.resolve().relative_to(REPO_ROOT))  # noqa: E731
    files = [key_path, OUT / "scene_scores_ie_v7.json", Path(__file__),
             REPO_ROOT / "independent_examiner/stage4_evidence/metrics/safety/collision.py",
             REPO_ROOT / "independent_examiner/stage4_evidence/add_collision.py",
             REPO_ROOT / "case1_navsim/experiments/exp1_external_validity_analysis.py", OUT / "PREREGISTRATION.md"]
    files += sorted(COLLISION.glob("*.csv"))
    h["amendment_v7_ie_v7_collision_gate"] = {"written_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                              "sha256": {rel(f): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
    json.dump(h, open(hp, "w"), indent=1)
    n_col = sum(v for e in key["scenes"].values() for v in e["ie_v7_collision"].values())
    n_flip = sum(np.sign(e["pair_diff"]["ie_v7"]["safety"][k]) != np.sign(e["pair_diff"]["ie_v6"]["safety"][k])
                 for e in key["scenes"].values() for k in e["pair_diff"]["ie_v7"]["safety"])
    print(f"[exp1] ie_v7 added: {len(key['scenes'])} scenes, {n_col} colliding plans of {3 * len(key['scenes'])}, "
          f"{n_flip} pairs whose order changes vs ie_v6")


if __name__ == "__main__":
    main()
