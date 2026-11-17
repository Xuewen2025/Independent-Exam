"""
independent_examiner/stage4_evidence/add_road_departure.py

IE v3, stage 4: builds `<store>_v3/` from a v1 evidence store by appending the safety metric road_departure_depth
(stage1_goal_definition/v3/banks/safety.yaml) to every source's evidence and the family `any_scene` to every scene's
safety tags. The v1 columns and tags are copied unchanged (checked), so v1 metrics score identically on the v3 store.

  road_departure_depth   computed on the source's pdm_simulated states (<store>/inputs/trajectories/<source>.npz),
                         the planner-independent ego dimensions (goal_exam_full/inputs/scene_context) and the drivable area of
                         the rule context (goal_exam_full_v2/inputs/rule_context, extract_rule_context.py)

`inputs/` and `general/` of the v1 store are symlinked into the v3 store (read-only re-use).

Usage:
    PYTHONPATH=. python independent_examiner/stage4_evidence/add_road_departure.py goal_exam_full [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import RESULTS_ROOT, STAGE1_DIR  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.extract_rule_context import load_rule_context  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.rules.road import road_departure_depth  # noqa: E402

METRIC, FAMILY = "road_departure_depth", "any_scene"
RULE_CONTEXT = RESULTS_ROOT / "goal_exam_full_v2" / "inputs" / "rule_context"
SCENE_CONTEXT = RESULTS_ROOT / "goal_exam_full" / "inputs" / "scene_context"
PARAMS = next(m for m in yaml.safe_load(open(STAGE1_DIR / "v3" / "banks" / "safety.yaml"))["metrics"] if m["metric_name"] == METRIC)["params"]

_G = {}


def _init(store: str, sources):
    _G["store"] = Path(store)
    _G["sim"] = {}
    for s in sources:
        with np.load(_G["store"] / "inputs" / "trajectories" / f"{s}.npz") as d:
            _G["sim"][s] = ({str(t): i for i, t in enumerate(d["tokens"])}, d["sim_states"])


def _scene(token: str):
    rc = load_rule_context(RULE_CONTEXT / f"{token}.npz")
    dims = load_scene_context(SCENE_CONTEXT / f"{token}.npz")["ego_dims"]  # planner-independent; complete in the main store
    out = {}
    for s, (idx, sim) in _G["sim"].items():
        out[s] = road_departure_depth(sim[idx[token]], rc, dims, **PARAMS) if token in idx else float("nan")
    return token, out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("store")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    src_dir = RESULTS_ROOT / args.store
    dst = RESULTS_ROOT / f"{args.store}_v3"
    (dst / "evidence").mkdir(parents=True, exist_ok=True)
    for sub in ("inputs", "general"):
        if (src_dir / sub).exists() and not (dst / sub).exists():
            (dst / sub).symlink_to(src_dir / sub)

    tags = json.load(open(src_dir / "scene_tags.json"))
    tokens = sorted(tags["tags"])
    sources = sorted(p.stem for p in (src_dir / "evidence").glob("*.csv"))
    sources = [s for s in sources if (src_dir / "inputs" / "trajectories" / f"{s}.npz").exists()]
    with Pool(args.workers, initializer=_init, initargs=(str(src_dir), sources)) as pool:
        vals = dict(pool.imap_unordered(_scene, tokens, chunksize=32))

    for s in sources:
        with open(src_dir / "evidence" / f"{s}.csv") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0])
        assert METRIC not in cols, f"{s}: {METRIC} already present"
        with open(dst / "evidence" / f"{s}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols + [METRIC])
            w.writeheader()
            for r in rows:
                w.writerow({**r, METRIC: repr(vals[r["scene_token"]][s])})
    v3 = dict(tags)
    v3["tags"] = {t: {**g, "safety": list(g["safety"]) + [FAMILY]} for t, g in tags["tags"].items()}
    v3["family_counts"] = {**tags.get("family_counts", {}), f"safety/{FAMILY}": len(tokens)}
    v3["ie_v3"] = {"base_store": args.store, "added_metric": METRIC, "params": PARAMS, "added_family": FAMILY}
    json.dump(v3, open(dst / "scene_tags.json", "w"), indent=1)
    for s in sources:
        x = np.array([vals[t][s] for t in tokens])
        print(f"[road] {args.store} {s:22s} defined {np.isfinite(x).mean():.3f}  departed {np.nanmean(x > 0):.3f}  mean depth {np.nanmean(x):.3f} m")
    print(f"[road] wrote {dst}")


if __name__ == "__main__":
    main()
