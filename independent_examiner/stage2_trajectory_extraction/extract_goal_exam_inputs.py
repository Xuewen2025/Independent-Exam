"""
independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py

Goal Examiner, data extraction (navsim env). For every scene of the split
and every trajectory source, saves BOTH the planner_raw waypoints and the
pdm_simulated (official LQR + bicycle model) execution, plus the
planner-independent scene context (logged agents from the official metric
cache) used by the deterministic metrics and the scenario tagger.

Sources: the registered planners (case1_navsim/planners/planners.yaml) and the two
reference anchors `human` (logged trajectory) and `pdm_closed` (metric
cache reference planner). Anchors are only used for normalization; they
are never ranked.

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh
    cd /home/ubuntu/evaluation
    PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
    PYTHONPATH=. $PY independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py --split debug
    PYTHONPATH=. $PY independent_examiner/stage2_trajectory_extraction/extract_goal_exam_inputs.py --split navtest

Outputs (case1_navsim/results/quantitative/goal_exam[_debug]/inputs/):
    trajectories/<source>.npz    tokens, raw_poses, raw_dt, sim_states, initial_states, pdms, pdm_closed_pdms
    scene_context/<token>.npz    see goal_exam/extraction/scene_context.py
    extraction_metadata.json     sources, scene count, PDMS cross-check vs case1_navsim/results/quantitative/general_eval*
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import lzma
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from independent_examiner.registry import SPLITS, general_eval_results_dir, goal_exam_results_dir  # noqa: E402
from case1_navsim.planners.registry import available_planners  # noqa: E402
from case1_navsim.benchmark.run_general_eval import load_config, resolve_split  # noqa: E402

PLANNER_SOURCES = tuple(available_planners())  # every planner registered in case1_navsim/planners/planners.yaml
REFERENCE_SOURCES = ("human", "pdm_closed")
CHECKPOINT_EVERY = 250  # scenes between resume checkpoints


def output_dir(split: str) -> Path:
    return goal_exam_results_dir(split) / "inputs"


def general_eval_pdms(split: str, planner: str) -> dict:
    path = general_eval_results_dir(split) / planner / "per_scene.csv"
    if not path.exists():
        return {}
    with open(path) as f:
        return {row["scene_token"]: float(row["pdms"]) for row in csv.DictReader(f)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[1])
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--sources", default=",".join(PLANNER_SOURCES + REFERENCE_SOURCES))
    parser.add_argument("--max-scenes", type=int, default=None, help="Development only: truncate the token list.")
    args = parser.parse_args()
    sources = [s for s in args.sources.split(",") if s]

    from navsim.common.dataclasses import SensorConfig

    from case1_navsim.benchmark import navsim_pdm_runner
    from independent_examiner.stage2_trajectory_extraction import trajectory_extractor as te
    from independent_examiner.stage2_trajectory_extraction.scene_context import build_scene_context, save_scene_context
    from case1_navsim.planners.registry import build_planner

    cfg = load_config()
    split_cfg = resolve_split(cfg, args.split)
    dataset_root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    data_split = cfg["evaluation_protocol"]["data_split"]
    log_path = dataset_root / "navsim_logs" / data_split
    blobs_path = dataset_root / "sensor_blobs" / data_split

    components = navsim_pdm_runner.build_official_scoring_components()
    planners = {s: build_planner(s) for s in sources if s in PLANNER_SOURCES}
    loaders = {}

    def loader_for(sensor_config) -> object:
        key = repr(sensor_config)
        if key not in loaders:
            loaders[key] = navsim_pdm_runner.build_scene_loader(log_path, blobs_path, split_cfg.scene_filter, sensor_config)
        return loaders[key]

    source_loader = {s: loader_for(p.navsim_agent.get_sensor_config()) for s, p in planners.items()}
    if "human" in sources:
        source_loader["human"] = loader_for(SensorConfig.build_no_sensors())
    base_loader = loader_for(SensorConfig.build_no_sensors())
    mc_loader = navsim_pdm_runner.load_metric_cache_loader(Path(split_cfg.metric_cache_path))
    tokens = sorted(set(base_loader.tokens) & set(mc_loader.tokens))
    if args.max_scenes:
        tokens = tokens[: args.max_scenes]
    print(f"[extract] split={args.split} scenes={len(tokens)} sources={sources}")

    out = output_dir(args.split)
    ctx_dir = out / "scene_context"
    buffers = {s: {k: [] for k in ("raw_poses", "raw_dt", "sim_states", "initial_states", "pdms", "pdm_closed_pdms")} for s in sources}
    # Resume checkpoint (one per source list): buffers of the first `done` scenes, rewritten
    # atomically every CHECKPOINT_EVERY scenes so a machine shutdown loses at most that many.
    partial_path = out / f".partial_{'_'.join(sources)}.pkl"
    done = 0
    if partial_path.exists():
        with open(partial_path, "rb") as f:
            partial = pickle.load(f)
        if partial["tokens"] == tokens:
            buffers, done = partial["buffers"], partial["done"]
            print(f"[extract] resuming from {partial_path}: {done}/{len(tokens)} scenes already extracted")
        else:
            print(f"[extract] ignoring stale {partial_path} (different token list)")
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for i, token in enumerate(tokens):
        if i < done:
            continue
        with lzma.open(mc_loader.metric_cache_paths[token], "rb") as f:
            metric_cache = pickle.load(f)
        ctx_path = ctx_dir / f"{token}.npz"
        if not ctx_path.exists():
            save_scene_context(build_scene_context(metric_cache), ctx_path)
        init = te.initial_state_array(metric_cache)
        raw_template = None
        for s in sources:
            if s in planners:
                agent = planners[s].navsim_agent
                agent_input = source_loader[s].get_agent_input_from_token(token)
                if agent.requires_scene:
                    traj = agent.compute_trajectory(agent_input, source_loader[s].get_scene_from_token(token))
                else:
                    traj = agent.compute_trajectory(agent_input)
                ex = te.extract_from_navsim_trajectory(metric_cache, traj, components)
                raw_template = raw_template or traj
            elif s == "human":
                scene = source_loader[s].get_scene_from_token(token)
                traj = scene.get_future_trajectory(num_trajectory_frames=8)
                ex = te.extract_from_navsim_trajectory(metric_cache, traj, components)
                raw_template = raw_template or traj
            elif s == "pdm_closed":
                interval = raw_template.trajectory_sampling.interval_length if raw_template else 0.5
                n = raw_template.trajectory_sampling.num_poses if raw_template else 8
                ex = te.extract_pdm_closed(metric_cache, components, interval, n)
            else:
                raise ValueError(f"unknown source {s!r}")
            b = buffers[s]
            b["raw_poses"].append(ex.raw_poses)
            b["raw_dt"].append(ex.raw_interval_s)
            b["sim_states"].append(ex.sim_states)
            b["initial_states"].append(init)
            b["pdms"].append(ex.pdms)
            b["pdm_closed_pdms"].append(ex.pdm_closed_pdms)
        if (i + 1) % 20 == 0 or i + 1 == len(tokens):
            el = time.time() - t_start
            n_new = i + 1 - done
            print(f"[extract] {i + 1}/{len(tokens)} scenes ({el:.0f}s, eta {el / n_new * (len(tokens) - i - 1):.0f}s)", flush=True)
        if (i + 1) % CHECKPOINT_EVERY == 0:
            tmp = partial_path.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                pickle.dump({"tokens": tokens, "buffers": buffers, "done": i + 1}, f, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(tmp, partial_path)

    traj_dir = out / "trajectories"
    traj_dir.mkdir(parents=True, exist_ok=True)
    cross_check = {}
    for s, b in buffers.items():
        arrays = {k: np.asarray(v) for k, v in b.items()}
        np.savez_compressed(traj_dir / f"{s}.npz", tokens=np.array(tokens), **arrays)
        if s in PLANNER_SOURCES:
            ref = general_eval_pdms(args.split, s)
            common = [k for k, t in enumerate(tokens) if t in ref]
            diffs = [abs(arrays["pdms"][k] - ref[tokens[k]]) for k in common]
            cross_check[s] = {
                "compared_scenes": len(common),
                "max_abs_diff": float(max(diffs)) if diffs else None,
                "matches_general_eval": bool(diffs) and bool(max(diffs) < 1e-9),
            }
        print(f"[extract] {s}: saved {len(tokens)} scenes, mean PDMS {np.mean(arrays['pdms']):.4f}")

    # Extracting a subset of sources (e.g. newly added planners) keeps the other sources'
    # trajectories and merges their metadata instead of overwriting it (under a file lock,
    # so several single-source extractions can run concurrently).
    import fcntl

    meta_path = out / "extraction_metadata.json"
    lock = open(out / ".extraction_metadata.lock", "w")
    fcntl.flock(lock, fcntl.LOCK_EX)
    previous = json.load(open(meta_path)) if meta_path.exists() else None
    if previous and previous["number_of_scenes"] != len(tokens):
        sys.exit(f"existing extraction has {previous['number_of_scenes']} scenes, this run {len(tokens)}; refusing to mix")
    all_sources = sorted(set(sources) | set(previous["sources"] if previous else []))
    cross_check = {**(previous or {}).get("pdms_cross_check_vs_general_eval", {}), **cross_check}
    meta = {
        "split": args.split,
        "number_of_scenes": len(tokens),
        "sources": all_sources,
        "reference_sources": [s for s in all_sources if s in REFERENCE_SOURCES],
        "pdms_cross_check_vs_general_eval": cross_check,
        "runs": (previous or {}).get("runs", [{k: previous[k] for k in ("sources", "created_utc", "command") if k in previous}] if previous else [])
        + [{"sources": sources, "created_utc": datetime.datetime.utcnow().isoformat() + "Z", "command": " ".join(sys.argv)}],
        "navsim_commit": subprocess.run(
            ["git", "-C", os.environ["NAVSIM_DEVKIT_ROOT"], "rev-parse", "HEAD"], capture_output=True, text=True
        ).stdout.strip(),
        "scoring_config": str(navsim_pdm_runner.default_scoring_parameters_config_path()),
        "metric_cache_path": str(split_cfg.metric_cache_path),
        "created_utc": datetime.datetime.utcnow().isoformat() + "Z",
        "command": " ".join(sys.argv),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    fcntl.flock(lock, fcntl.LOCK_UN)
    print(json.dumps(cross_check, indent=2))
    partial_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
