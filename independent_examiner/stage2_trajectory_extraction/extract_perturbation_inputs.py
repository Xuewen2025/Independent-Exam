"""
independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py

Goal Examiner, recoverability counterfactuals (navsim env). For every
scene and every trajectory source already extracted by
independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py, applies the deterministic waypoint
perturbations of the bank entry `perturbation_failure_rate`
(goal_exam/extraction/perturbations.py) to the source's planner_raw
waypoints and re-executes ALL of them with the official NAVSIM LQR +
bicycle simulator and PDM scorer (one batched call per scene, PDM-Closed
as proposal 0, exactly as in the official pdm_score). No planner is
re-run: the perturbation acts on the plan, not on the planner's inputs.

A perturbed proposal FAILS if the official scorer gives it an at-fault
collision (no_at_fault_collisions < 1, i.e. 0 or the static-object 0.5)
or a drivable-area violation (drivable_area_compliance < 1). The
unperturbed plan is scored in the same call as a cross-check
(`nominal_*`, must match the extracted PDMS sub-scores' failure).

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh
    PYTHONPATH=. $PY independent_examiner/stage2_trajectory_extraction/extract_perturbation_inputs.py --split navtest --workers 2

Outputs (case1_navsim/results/quantitative/goal_exam[_*]/inputs/perturbation/):
    <source>.npz   tokens, failures (S, N) bool, no_collision (S, N), drivable_area (S, N),
                   nominal_failure (S,), perturbation_names (N,)
    perturbation_metadata.json   perturbation params + bank entry hash
"""

from __future__ import annotations

import argparse
import datetime
import json
import lzma
import os
import pickle
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from independent_examiner.stage2_trajectory_extraction.perturbations import apply, perturbation_set  # noqa: E402
from independent_examiner.registry import SPLITS, bank_by_name, goal_exam_results_dir  # noqa: E402

PERTURBATION_METRIC = "perturbation_failure_rate"
CHECKPOINT_EVERY = 500  # scenes between resume checkpoints

_W = {}  # per-worker state


def _init_worker(sources, trajs, params):
    from case1_navsim.benchmark import navsim_pdm_runner

    _W["components"] = navsim_pdm_runner.build_official_scoring_components()
    _W["sources"], _W["trajs"], _W["perts"] = sources, trajs, perturbation_set(params)


def _scene(args):
    k, token, cache_path = args
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import get_trajectory_as_array, transform_trajectory
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    comp = _W["components"]
    with lzma.open(cache_path, "rb") as f:
        mc = pickle.load(f)
    sampling = comp.simulator.proposal_sampling
    ego0 = mc.ego_state
    proposals = [get_trajectory_as_array(mc.trajectory, sampling, ego0.time_point)]  # PDM-Closed, as officially
    layout = []
    for s in _W["sources"]:
        raw = _W["trajs"][s]["raw_poses"][k]
        dt = float(_W["trajs"][s]["raw_dt"][k])
        ts = TrajectorySampling(num_poses=len(raw), interval_length=dt)
        for name, kind, value in [("nominal", None, None)] + _W["perts"]:
            poses = raw if kind is None else apply(raw, kind, value)
            traj = Trajectory(poses.astype(np.float32), ts)
            proposals.append(get_trajectory_as_array(transform_trajectory(traj, ego0), sampling, ego0.time_point))
            layout.append((s, name))
    states = comp.simulator.simulate_proposals(np.stack(proposals), ego0)
    comp.scorer.score_proposals(states, mc.observation, mc.centerline, mc.route_lane_ids, mc.drivable_area_map)
    multi = np.asarray(comp.scorer._multi_metrics)[:, 1:]  # drop PDM-Closed
    nc, da = multi[MultiMetricIndex.NO_COLLISION], multi[MultiMetricIndex.DRIVABLE_AREA]
    out = {}
    n = 1 + len(_W["perts"])
    for i, s in enumerate(_W["sources"]):
        sl = slice(i * n, (i + 1) * n)
        out[s] = (nc[sl].copy(), da[sl].copy())
    return k, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-scenes", type=int, default=None, help="development only")
    parser.add_argument("--sources", default=None, help="comma-separated subset (default: every extracted source); "
                        "other sources' existing perturbation outputs are kept and their metadata merged")
    parser.add_argument("--results-dir", default=None, help="override the split's goal-exam results dir (metric cache still from --split)")
    args = parser.parse_args()
    from case1_navsim.benchmark import navsim_pdm_runner
    from independent_examiner.stage5_calibration.normalizer import bank_entry_hash
    from case1_navsim.benchmark.run_general_eval import load_config, resolve_split

    item = bank_by_name("safety")[PERTURBATION_METRIC]
    params = item.params
    perts = perturbation_set(params)

    inputs = (Path(args.results_dir) if args.results_dir else goal_exam_results_dir(args.split)) / "inputs"
    trajs = {}
    for path in sorted((inputs / "trajectories").glob("*.npz")):
        with np.load(path) as z:
            trajs[path.stem] = {"tokens": z["tokens"], "raw_poses": z["raw_poses"], "raw_dt": z["raw_dt"], "pdms": z["pdms"]}
    if not trajs:
        sys.exit(f"no trajectories under {inputs}; run extract_goal_exam_inputs.py first")
    if args.sources:
        wanted = [x for x in args.sources.split(",") if x]
        missing = sorted(set(wanted) - set(trajs))
        if missing:
            sys.exit(f"no extracted trajectories for {missing}")
        trajs = {k: v for k, v in trajs.items() if k in wanted}
    sources = sorted(trajs)
    tokens = [str(t) for t in trajs[sources[0]]["tokens"]]
    if any([str(t) for t in trajs[s]["tokens"]] != tokens for s in sources):
        sys.exit("trajectory sources disagree on the token list")
    if args.max_scenes:
        tokens = tokens[: args.max_scenes]

    split_cfg = resolve_split(load_config(), args.split)
    mc_loader = navsim_pdm_runner.load_metric_cache_loader(Path(split_cfg.metric_cache_path))
    jobs = [(k, t, mc_loader.metric_cache_paths[t]) for k, t in enumerate(tokens)]
    print(f"[perturb] split={args.split} scenes={len(tokens)} sources={sources} perturbations={[p[0] for p in perts]}", flush=True)

    n = 1 + len(perts)
    nc = {s: np.zeros((len(tokens), n)) for s in sources}
    da = {s: np.zeros((len(tokens), n)) for s in sources}
    finished = np.zeros(len(tokens), dtype=bool)
    out_dir = inputs / "perturbation"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Resume checkpoint (per source list), rewritten atomically every CHECKPOINT_EVERY scenes.
    partial_path = out_dir / f".partial_{'_'.join(sources)}.npz"
    if partial_path.exists():
        with np.load(partial_path) as z:
            if [str(t) for t in z["tokens"]] == tokens and z["nc"].shape == (len(sources), len(tokens), n):
                finished = z["finished"].copy()
                for i, s in enumerate(sources):
                    nc[s], da[s] = z["nc"][i].copy(), z["da"][i].copy()
                print(f"[perturb] resuming from {partial_path}: {int(finished.sum())}/{len(tokens)} scenes done", flush=True)

    def save_partial():
        tmp = partial_path.with_name(partial_path.stem + ".tmp.npz")
        np.savez(tmp, tokens=np.array(tokens), finished=finished,
                 nc=np.stack([nc[s] for s in sources]), da=np.stack([da[s] for s in sources]))
        os.replace(tmp, partial_path)

    jobs = [j for j in jobs if not finished[j[0]]]
    t0 = time.time()
    done = 0
    with Pool(args.workers, initializer=_init_worker, initargs=(sources, trajs, params)) as pool:
        for k, res in pool.imap_unordered(_scene, jobs, chunksize=4):
            for s, (a, b) in res.items():
                nc[s][k], da[s][k] = a, b
            finished[k] = True
            done += 1
            if done % 100 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[perturb] {done}/{len(jobs)} ({el:.0f}s, eta {el / done * (len(jobs) - done):.0f}s)", flush=True)
            if done % CHECKPOINT_EVERY == 0:
                save_partial()
    if not finished.all():
        sys.exit(f"[perturb] {int((~finished).sum())} scenes missing after the pool finished")

    summary = {}
    for s in sources:
        fail = (nc[s] < 1.0) | (da[s] < 1.0)
        np.savez_compressed(
            out_dir / f"{s}.npz",
            tokens=np.array(tokens),
            failures=fail[:, 1:],
            no_collision=nc[s][:, 1:],
            drivable_area=da[s][:, 1:],
            nominal_failure=fail[:, 0],
            perturbation_names=np.array([p[0] for p in perts]),
        )
        summary[s] = {"nominal_failure_rate": float(fail[:, 0].mean()), "perturbation_failure_rate": float(fail[:, 1:].mean())}
        # cross-check: a multiplicative zero in the extracted official PDMS must be a nominal failure here
        # (pdm_closed excluded: its extracted PDMS is the 10 Hz reference, its "raw" plan is the 0.5 s subsample)
        if s != "pdm_closed":
            zero = trajs[s]["pdms"][: len(tokens)] == 0.0
            bad = int((zero & ~fail[:, 0]).sum())
            summary[s]["pdms_zero_without_nominal_failure"] = bad
            if bad:
                sys.exit(f"[perturb] {s}: {bad} scenes have official PDMS 0 but no nominal failure -- re-simulation mismatch")
        print(f"[perturb] {s}: nominal fail {summary[s]['nominal_failure_rate']:.3f}, perturbed fail {summary[s]['perturbation_failure_rate']:.3f}")
    # A --sources subset run merges into the existing metadata (same definition and scenes only).
    meta_path = out_dir / "perturbation_metadata.json"
    previous = json.load(open(meta_path)) if args.sources and meta_path.exists() else None
    if previous and (previous["bank_entry_sha256"] != bank_entry_hash(item) or previous["number_of_scenes"] != len(tokens)):
        sys.exit("existing perturbation outputs use a different definition or scene count; re-run without --sources")
    if previous:
        summary = {**previous["summary"], **summary}
    meta = {
        "split": args.split,
        "number_of_scenes": len(tokens),
        "sources": sorted(set(sources) | set(previous["sources"] if previous else [])),
        "metric": PERTURBATION_METRIC,
        "params": params,
        "perturbations": [p[0] for p in perts],
        "bank_entry_sha256": bank_entry_hash(item),
        "failure_rule": "no_at_fault_collisions < 1 or drivable_area_compliance < 1 (official PDM scorer)",
        "summary": summary,
        "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "command": " ".join(sys.argv),
    }
    if previous:
        meta["runs"] = previous.get("runs", [{k: previous[k] for k in ("sources", "created_utc", "command")}]) + [
            {k: meta[k] for k in ("created_utc", "command")} | {"sources": sources}
        ]
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    partial_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
