"""
independent_examiner/stage4_evidence/compute_empirical_redundancy.py

Stage 4, empirical part: R_empirical(m_i, m_j) = |Spearman rho| of the
per-scene values of two implemented bank metrics of the same goal,
computed on the REFERENCE population (CV, EgoMLP, TransFuser, human,
PDM-Closed) over the CALIBRATION side of a frozen scene split (or all
scenes for the in-sample 630-scene set). Pairs are evaluated on scenes
where both metrics are defined.

  pooled      rho over the concatenation of all reference sources  -> R_empirical
  per_source  rho within each source (diagnostic)

It is only ever used as a SOFT constraint / tie-breaker by the composer
(see goal_exam/composer/exam_composer.py); it never removes a metric.

Usage:
    PYTHONPATH=. python independent_examiner/stage4_evidence/compute_empirical_redundancy.py --split navtest
    PYTHONPATH=. python independent_examiner/stage4_evidence/compute_empirical_redundancy.py --split navtest_full --scene-split navtest_full_logsplit_v2
Output: case1_navsim/results/quantitative/goal_exam[_*]/redundancy/empirical__<scene split or all>.json
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from independent_examiner.stage6_exam_composition.schema import pair_key  # noqa: E402
from independent_examiner.stage4_evidence.evidence_store import EvidenceStore  # noqa: E402
from independent_examiner.stage5_calibration.normalizer import REFERENCE_SOURCES, bank_entry_hash  # noqa: E402
from independent_examiner.registry import SPLITS, goal_exam_results_dir, load_bank, load_goals, split_tokens  # noqa: E402

MIN_PAIRS = 30


def _rho(x: np.ndarray, y: np.ndarray):
    ok = np.isfinite(x) & np.isfinite(y)
    n = int(ok.sum())
    if n < MIN_PAIRS or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return None, n
    return float(spearmanr(x[ok], y[ok]).statistic), n


def empirical_path(split: str, scene_split) -> Path:
    return goal_exam_results_dir(split) / "redundancy" / f"empirical__{scene_split or 'all'}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--scene-split", default=None, help="frozen log split id; only its CALIBRATION side is used")
    args = parser.parse_args()

    results = goal_exam_results_dir(args.split)
    if args.scene_split:
        store = EvidenceStore(results, tokens=split_tokens(args.scene_split, "calibration", EvidenceStore(results).all_tokens))
    else:
        store = EvidenceStore(results)
    missing = set(REFERENCE_SOURCES) - set(store.sources())
    if missing:
        sys.exit(f"reference sources missing evidence: {sorted(missing)}")

    goals_out = {}
    for goal in load_goals():
        items = [i for i in load_bank(goal) if i.implemented]
        names = [i.metric_name for i in items]
        cols = {s: store.values(s) for s in REFERENCE_SOURCES}
        pairs = {}
        for a in names:
            for b in names:
                if a >= b:
                    continue
                pooled_x = np.concatenate([cols[s][a] for s in REFERENCE_SOURCES])
                pooled_y = np.concatenate([cols[s][b] for s in REFERENCE_SOURCES])
                rho, n = _rho(pooled_x, pooled_y)
                per_source = {}
                for s in REFERENCE_SOURCES:
                    r, ns = _rho(cols[s][a], cols[s][b])
                    per_source[s] = {"rho": r, "n": ns}
                pairs[pair_key(a, b)] = {
                    "metric_a": min(a, b),
                    "metric_b": max(a, b),
                    "rho": rho,
                    "redundancy": None if rho is None else abs(rho),
                    "n": n,
                    "per_source": per_source,
                }
        goals_out[goal] = {
            "metrics": names,
            "bank_entry_sha256": {i.metric_name: bank_entry_hash(i) for i in items},
            "pairs": pairs,
        }

    out = {
        "kind": "empirical_redundancy",
        "definition": "|Spearman rho| of per-scene values, pooled over the reference sources; scenes where both metrics are defined",
        "split": args.split,
        "scene_split": args.scene_split,
        "scene_split_side": "calibration" if args.scene_split else "all (in-sample)",
        "number_of_scenes": len(store.tokens),
        "tokens_sha256": hashlib.sha256("\n".join(store.tokens).encode()).hexdigest(),
        "reference_sources": list(REFERENCE_SOURCES),
        "min_pairs": MIN_PAIRS,
        "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "goals": goals_out,
    }
    path = empirical_path(args.split, args.scene_split)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    for goal, g in goals_out.items():
        top = sorted((p for p in g["pairs"].values() if p["redundancy"] is not None), key=lambda p: -p["redundancy"])[:5]
        print(f"[empirical] {goal}: top |rho| " + ", ".join(f"{p['metric_a']}~{p['metric_b']}={p['redundancy']:.2f}" for p in top))
    print(f"[empirical] wrote {path}")


if __name__ == "__main__":
    main()
