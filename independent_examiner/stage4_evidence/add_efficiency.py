"""
independent_examiner/stage4_evidence/add_efficiency.py

IE v4, stage 4: builds `<store>_v4/` from a v3 evidence store by appending the efficiency goal
(stage1_goal_definition/v4/banks/efficiency.yaml) to every source's evidence and the efficiency families
(stage1_goal_definition/v4/scenarios.yaml: free_road, following, launch) to every scene's tags. The v3 columns and
tags are copied unchanged, so v3 safety / comfort metrics score identically on the v4 store. The collision gate
(<store>/collision/) is copied as well.

  efficiency metrics   computed on the source's pdm_simulated states (<store>/inputs/trajectories/<source>.npz), the
                       scene context (all logged objects) and the rule context (goal_exam_full_v2/inputs/rule_context)
  efficiency families  tagged from the logged `human` trajectory, the scene context and the rule context only

`inputs/` of the v3 store is symlinked into the v4 store (read-only re-use).

Usage:
    IE_CONFIG=v4 PYTHONPATH=. python independent_examiner/stage4_evidence/add_efficiency.py goal_exam_full_v3 [--workers 8]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import warnings
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import IE_CONFIG, RESULTS_ROOT  # noqa: E402
from independent_examiner.registry import load_bank, load_scenarios  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.extract_rule_context import load_rule_context  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage3_scenario_tagging.scenario_tagger import ScenarioTagger  # noqa: E402
from independent_examiner.stage4_evidence.metrics.efficiency.efficiency import EFFICIENCY_METRICS  # noqa: E402
from independent_examiner.stage4_evidence.metrics.efficiency.opportunity import opportunity  # noqa: E402

GOAL = "efficiency"
RULE_CONTEXT = RESULTS_ROOT / "goal_exam_full_v2" / "inputs" / "rule_context"
_G: dict = {}


def _init(store: str, sources, params, scen):
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    _G["store"], _G["params"] = Path(store), params
    _G["tagger"] = ScenarioTagger({"interactive_agent_types": scen["interactive_agent_types"], GOAL: scen[GOAL]})
    _G["tr"] = {}
    for s in sources:
        with np.load(_G["store"] / "inputs" / "trajectories" / f"{s}.npz") as d:
            _G["tr"][s] = ({str(t): i for i, t in enumerate(d["tokens"])}, {k: d[k] for k in ("sim_states", "raw_poses", "raw_dt", "initial_states")})


def _scene(token: str):
    rc = load_rule_context(RULE_CONTEXT / f"{token}.npz")
    ctx = load_scene_context(_G["store"] / "inputs" / "scene_context" / f"{token}.npz")
    out = {}
    for s, (idx, d) in _G["tr"].items():
        if token not in idx:
            out[s] = {m: float("nan") for m in _G["params"]}
            continue
        o = opportunity(d["sim_states"][idx[token]], ctx, rc)
        out[s] = {m: float(EFFICIENCY_METRICS[m](o, **p)) for m, p in _G["params"].items()}
    i, h = _G["tr"]["human"]
    fams = _G["tagger"].tag(ctx, h["raw_poses"][i[token]], float(h["raw_dt"][i[token]]), h["initial_states"][i[token]], rc)[GOAL]
    return token, out, fams


def main() -> None:
    assert IE_CONFIG == "v4", "run with IE_CONFIG=v4"
    ap = argparse.ArgumentParser()
    ap.add_argument("store", help="a v3 store, e.g. goal_exam_full_v3")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    src = RESULTS_ROOT / args.store
    dst = RESULTS_ROOT / (args.store[:-3] + "_v4" if args.store.endswith("_v3") else args.store + "_v4")
    (dst / "evidence").mkdir(parents=True, exist_ok=True)
    if not (dst / "inputs").exists():
        (dst / "inputs").symlink_to(os.path.realpath(src / "inputs"))
    if (src / "collision").exists() and not (dst / "collision").exists():
        shutil.copytree(src / "collision", dst / "collision")

    params = {i.metric_name: i.params for i in load_bank(GOAL) if i.implemented}
    assert set(params) == set(EFFICIENCY_METRICS), "bank / code drift"
    tags = json.load(open(src / "scene_tags.json"))
    tokens = sorted(tags["tags"])
    sources = sorted(p.stem for p in (src / "evidence").glob("*.csv") if (src / "inputs" / "trajectories" / f"{p.stem}.npz").exists())
    assert "human" in sources, "efficiency families are tagged from the human source"
    vals, fams = {}, {}
    with Pool(args.workers, initializer=_init, initargs=(str(src), sources, params, load_scenarios())) as pool:
        for k, (tok, v, f) in enumerate(pool.imap_unordered(_scene, tokens, chunksize=16)):
            vals[tok], fams[tok] = v, f
            if k % 1000 == 0:
                print(f"  {k}/{len(tokens)}", flush=True)

    for s in sources:
        with open(src / "evidence" / f"{s}.csv") as f:
            rows = list(csv.DictReader(f))
        cols = list(rows[0])
        assert not set(params) & set(cols), f"{s}: efficiency columns already present"
        with open(dst / "evidence" / f"{s}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols + list(params))
            w.writeheader()
            for r in rows:
                w.writerow({**r, **{m: repr(vals[r["scene_token"]][s][m]) for m in params}})
    v4 = dict(tags)
    v4["tags"] = {t: {**g, GOAL: fams[t]} for t, g in tags["tags"].items()}
    fam_names = list(load_scenarios()[GOAL]["families"])
    v4["family_counts"] = {**tags.get("family_counts", {}), GOAL: {f: sum(f in fams[t] for t in tokens) for f in fam_names}}
    v4["ie_v4"] = {"base_store": args.store, "added_goal": GOAL, "params": params, "rule_context": str(RULE_CONTEXT.relative_to(RESULTS_ROOT))}
    json.dump(v4, open(dst / "scene_tags.json", "w"), indent=1)
    print("[efficiency] families:", v4["family_counts"][GOAL])
    for s in sources:
        print(f"[efficiency] {s:20s} " + "  ".join(f"{m} {np.nanmean([vals[t][s][m] for t in tokens]):.3f}" for m in params))
    print(f"[efficiency] wrote {dst}")


if __name__ == "__main__":
    main()
