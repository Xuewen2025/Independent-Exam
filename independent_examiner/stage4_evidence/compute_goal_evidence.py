"""
independent_examiner/stage4_evidence/compute_goal_evidence.py

Goal Examiner, deterministic evidence (Stages 6 + 10), runs in either
environment (numpy + shapely only):

  1. tags every scene with scenario families (rule-based, from the
     logged `human` trajectory + logged agents only);
  2. computes EVERY implemented bank metric on the pdm_simulated
     trajectory of every source (perturbation_failure_rate on the stored
     outcomes of independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py, which must have
     run with the CURRENT bank definition), plus the planner_raw comfort
     diagnostics (`raw__*`) and plan_execution_discrepancy (`exec_*`).

Raw values are stored as-is (Stage 10: "raw values must always be stored
before normalization"); NaN means "metric undefined on this scene".

Usage:
    PYTHONPATH=. python independent_examiner/stage4_evidence/compute_goal_evidence.py --split navtest
Outputs (case1_navsim/results/quantitative/goal_exam[_debug]/):
    scene_tags.json
    evidence/<source>.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from independent_examiner.stage3_scenario_tagging.scenario_tagger import ScenarioTagger  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context  # noqa: E402
from independent_examiner.stage2_trajectory_extraction.extract_rule_context import load_rule_context  # noqa: E402
from independent_examiner.stage4_evidence.metrics.registry import check_bank_bindings, compute_all  # noqa: E402
from independent_examiner.registry import SPLITS, goal_exam_results_dir, load_goals, load_scenarios  # noqa: E402
from independent_examiner.paths import IE_CONFIG  # noqa: E402

V2 = IE_CONFIG != "v1"


def results_dir(split: str) -> Path:
    return goal_exam_results_dir(split)


def load_trajectories(inputs: Path) -> dict:
    out = {}
    for path in sorted((inputs / "trajectories").glob("*.npz")):
        with np.load(path) as z:
            out[path.stem] = {k: z[k] for k in z.files}
    if not out:
        raise FileNotFoundError(f"no trajectories under {inputs}; run independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py first")
    tokens = {s: tuple(v["tokens"]) for s, v in out.items()}
    if len(set(tokens.values())) != 1:
        raise RuntimeError(f"trajectory sources disagree on the scene token set: { {s: len(t) for s, t in tokens.items()} }")
    return out


def load_perturbations(inputs: Path, sources, tokens) -> dict:
    """{source: (S, N) bool failures}, verified against the current bank definition."""
    from independent_examiner.stage5_calibration.normalizer import bank_entry_hash
    from independent_examiner.stage4_evidence.metrics.registry import PERTURBATION_METRICS
    from independent_examiner.registry import bank_by_name

    pdir = inputs / "perturbation"
    meta_path = pdir / "perturbation_metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} missing; run independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py first")
    with open(meta_path) as f:
        meta = json.load(f)
    (metric,) = PERTURBATION_METRICS
    if meta["bank_entry_sha256"] != bank_entry_hash(bank_by_name("safety")[metric]):
        raise RuntimeError(f"{pdir} was produced for a different definition of {metric}; re-run extract_perturbation_inputs.py")
    out = {}
    for s in sources:
        with np.load(pdir / f"{s}.npz") as z:
            if [str(t) for t in z["tokens"]] != list(tokens):
                raise RuntimeError(f"perturbation/{s}.npz token list differs from the trajectories")
            out[s] = z["failures"]
    return out


def path_length(sim_states: np.ndarray) -> float:
    return float(np.linalg.norm(np.diff(sim_states[:, :2], axis=0), axis=1).sum())


def _evidence_for_scene(k: int, token: str, trajs: dict, ctx_dir: Path, interactive, params, perturb, prev_index=None) -> dict:
    ctx = load_scene_context(ctx_dir / f"{token}.npz")
    needs_rc = "rule_compliance" in params or "replan_position_deviation" in params.get("comfort", {})
    rc = load_rule_context(ctx_dir.parent / "rule_context" / f"{token}.npz") if needs_rc else None
    j = prev_index.get(rc["prev_token"]) if needs_rc else None
    human_len = path_length(trajs["human"]["sim_states"][k])
    row = {}
    for source, t in trajs.items():
        extra = {}
        if V2:
            prev = (t["raw_poses"][j], t["initial_states"][j]) if j is not None else None
            extra = dict(initial_state=t["initial_states"][k], rule_context=rc, prev_plan=prev)
        row[source] = compute_all(t["sim_states"][k], t["raw_poses"][k], float(t["raw_dt"][k]), ctx, interactive, params, perturb[source][k], **extra)
        if V2:  # progress gate inputs (independent_examiner/stage1_goal_definition/v2/progress_gate.yaml)
            row[source]["gate__human_length_m"] = human_len
            row[source]["gate__progress_ratio"] = path_length(t["sim_states"][k]) / human_len if human_len > 1e-6 else float("nan")
    return row


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--results-dir", default=None, help="override the split's results dir (e.g. a side experiment with its own inputs/)")
    args = parser.parse_args()

    out = Path(args.results_dir) if args.results_dir else results_dir(args.split)
    inputs = out / "inputs"
    trajs = load_trajectories(inputs)
    tokens = [str(t) for t in next(iter(trajs.values()))["tokens"]]
    if "human" not in trajs:
        raise RuntimeError("scenario tagging needs the `human` source")
    scen_cfg = load_scenarios()
    params = check_bank_bindings()
    interactive = list(scen_cfg["interactive_agent_types"])
    ctx_dir = inputs / "scene_context"

    tagger = ScenarioTagger(scen_cfg)
    human = trajs["human"]
    tags = {}
    for k, token in enumerate(tokens):
        ctx = load_scene_context(ctx_dir / f"{token}.npz")
        rc = load_rule_context(inputs / "rule_context" / f"{token}.npz") if "rule_compliance" in scen_cfg else None
        tags[token] = tagger.tag(ctx, human["raw_poses"][k], float(human["raw_dt"][k]), human["initial_states"][k], rc)
    counts = {g: {f: sum(f in v[g] for v in tags.values()) for f in scen_cfg[g]["families"]} for g in load_goals()}
    with open(out / "scene_tags.json", "w") as f:
        json.dump({"tagger_version": scen_cfg["tagger_version"], "number_of_scenes": len(tokens), "family_counts": counts, "tags": tags}, f, indent=1)
    print("[evidence] scenario family counts:", json.dumps(counts))

    perturb = load_perturbations(inputs, list(trajs), tokens)
    prev_index = {t: i for i, t in enumerate(tokens)}
    work = partial(_evidence_for_scene, trajs=trajs, ctx_dir=ctx_dir, interactive=interactive, params=params, perturb=perturb, prev_index=prev_index)
    with Pool(args.workers) as pool:
        rows = pool.starmap(work, list(enumerate(tokens)), chunksize=4)

    ev_dir = out / "evidence"
    ev_dir.mkdir(parents=True, exist_ok=True)
    for source in trajs:
        columns = list(rows[0][source].keys())
        with open(ev_dir / f"{source}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scene_token"] + columns)
            for token, row in zip(tokens, rows):
                w.writerow([token] + [repr(row[source][c]) for c in columns])
        print(f"[evidence] {source}: {len(tokens)} scenes x {len(columns)} values")


if __name__ == "__main__":
    main()
