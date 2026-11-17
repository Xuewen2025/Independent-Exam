"""
case1_navsim/experiments/goodhart_bestofn.py

Goodhart dose-response experiment (metric overfitting): how do independent
safety measures move when trajectory SELECTION is pushed toward the official
PDM score? No model is retrained.

DiffusionDrive proposes 20 candidate trajectories per scene and returns the
one its learned classifier ranks first. Dose = k: among the classifier's
top-k candidates, pick the one with the highest OFFICIAL score of the scene
itself (an oracle -- the strongest possible optimisation of the metric).
k = 1 is DiffusionDrive exactly; k = 20 is a full oracle over its candidates.
Two selection targets:
    pdms   official PDMS (multiplicative NC x DAC, weighted EP / TTC / comfort)
    safe   NC x DAC x TTC only (PDMS's safety terms, no progress / comfort)
Ties are broken by the classifier rank.

Every candidate is scored in its OWN official call [PDM-Closed, candidate],
exactly like navsim.evaluate.pdm_score (EP is normalised by the best progress
within the call, so batching candidates would change it).

Steps (each resumable; outputs under case1_navsim/results/quantitative/goal_exam_full_goodhart/):
    dump    GPU inference on the evaluation-side scenes of the frozen log split;
            stores all 20 candidates + classifier logits    -> candidates/diffusiondrive.npz
    score   official simulate + score of every candidate    -> candidates/diffusiondrive_scored.npz
    select  dose sources dd_k1, dd_pdms_k<k>, dd_safe_k<k> in the goal-exam input format
            (+ the `human` source and its perturbations, subset of the main run)
            -> inputs/trajectories/*.npz, general/<source>.csv
Afterwards (see case1_navsim/results/quantitative/goal_exam_full/RUN_goodhart.md):
    extract_perturbation_inputs.py --results-dir case1_navsim/results/quantitative/goal_exam_full_goodhart
    compute_goal_evidence.py       --results-dir case1_navsim/results/quantitative/goal_exam_full_goodhart

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh
    PYTHONPATH=. $PY case1_navsim/experiments/goodhart_bestofn.py dump
    PYTHONPATH=. $PY case1_navsim/experiments/goodhart_bestofn.py score --workers 7
    PYTHONPATH=. $PY case1_navsim/experiments/goodhart_bestofn.py select
"""

from __future__ import annotations

import argparse
import csv
import json
import lzma
import os
import pickle
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from independent_examiner.registry import goal_exam_results_dir, split_tokens  # noqa: E402

SPLIT = "navtest_full"
SCENE_SPLIT = "navtest_full_logsplit_v2"
PLANNER = "diffusiondrive"
MAIN = goal_exam_results_dir(SPLIT)
OUT = MAIN.parent / "goal_exam_full_goodhart"
CAND = OUT / "candidates"
DOSES = (1, 2, 3, 5, 10, 20)
SUBSCORES = ("no_collision", "drivable_area_compliance", "ego_progress", "time_to_collision", "comfort", "driving_direction", "pdms")
CHECKPOINT_EVERY = 250
MAX_SCENES = None  # development only (--max-scenes)


def eval_tokens():
    with np.load(MAIN / "inputs" / "trajectories" / "human.npz") as z:
        all_tokens = [str(t) for t in z["tokens"]]
    tokens = split_tokens(SCENE_SPLIT, "evaluation", all_tokens)
    return tokens[:MAX_SCENES] if MAX_SCENES else tokens


def _atomic_savez(path: Path, **arrays) -> None:
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# --- dump -------------------------------------------------------------------------------
def dump(args) -> None:
    from case1_navsim.benchmark import navsim_pdm_runner
    from case1_navsim.planners.registry import build_planner
    from case1_navsim.benchmark.run_general_eval import load_config, resolve_split

    tokens = eval_tokens()
    CAND.mkdir(parents=True, exist_ok=True)
    final = CAND / f"{PLANNER}.npz"
    if final.exists():
        print(f"[dump] {final} exists, skipped")
        return
    planner = build_planner(PLANNER)
    agent = planner.navsim_agent
    (decoder,) = [m for n, m in agent.named_modules() if n.endswith("diff_decoder")]
    captured = {}

    def hook(_module, _inputs, output):  # last call of the denoising loop = the candidates argmax'ed upstream
        poses_reg_list, poses_cls_list = output
        captured["reg"] = poses_reg_list[-1].detach().float().cpu().numpy()
        captured["cls"] = poses_cls_list[-1].detach().float().cpu().numpy()

    decoder.register_forward_hook(hook)
    cfg = load_config()
    split_cfg = resolve_split(cfg, SPLIT)
    root = Path(os.environ["OPENSCENE_DATA_ROOT"])
    ds = cfg["evaluation_protocol"]["data_split"]
    loader = navsim_pdm_runner.build_scene_loader(root / "navsim_logs" / ds, root / "sensor_blobs" / ds, split_cfg.scene_filter, agent.get_sensor_config())
    with np.load(MAIN / "inputs" / "trajectories" / f"{PLANNER}.npz") as z:
        main_raw = dict(zip([str(t) for t in z["tokens"]], z["raw_poses"]))

    partial = CAND / f".partial_{PLANNER}.npz"
    reg = np.zeros((len(tokens), 20, 8, 3), np.float32)
    cls = np.zeros((len(tokens), 20), np.float32)
    chosen = np.zeros((len(tokens), 8, 3), np.float64)
    done = 0
    if partial.exists():
        with np.load(partial) as z:
            if [str(t) for t in z["tokens"]] == tokens:
                done = int(z["done"])
                reg[:done], cls[:done], chosen[:done] = z["reg"][:done], z["cls"][:done], z["chosen"][:done]
                print(f"[dump] resuming at {done}/{len(tokens)}")
    t0 = time.time()
    for i in range(done, len(tokens)):
        traj = agent.compute_trajectory(loader.get_agent_input_from_token(tokens[i]))
        reg[i], cls[i], chosen[i] = captured["reg"][0], captured["cls"][0], np.asarray(traj.poses)
        if (i + 1) % 50 == 0:
            el = time.time() - t0
            print(f"[dump] {i + 1}/{len(tokens)} ({el:.0f}s, eta {el / (i + 1 - done) * (len(tokens) - i - 1):.0f}s)", flush=True)
        if (i + 1) % CHECKPOINT_EVERY == 0:
            _atomic_savez(partial, tokens=np.array(tokens), reg=reg, cls=cls, chosen=chosen, done=i + 1)
    # consistency: the classifier argmax is the trajectory the agent returned, and the main run's DD plan
    top = reg[np.arange(len(tokens)), cls.argmax(1)]
    d_self = float(np.abs(top - chosen).max())
    d_main = np.array([np.abs(chosen[k] - main_raw[t]).max() for k, t in enumerate(tokens)])
    print(f"[dump] max |argmax candidate - returned plan| = {d_self:.2e}; vs main-run DD plan: max {d_main.max():.2e}, "
          f"scenes > 1 cm: {int((d_main > 0.01).sum())}")
    np.savez(final, tokens=np.array(tokens), reg=reg, cls=cls, chosen=chosen, diff_vs_main=d_main)
    partial.unlink(missing_ok=True)


# --- score ------------------------------------------------------------------------------
_W = {}


def _init_worker():
    from case1_navsim.benchmark import navsim_pdm_runner

    _W["components"] = navsim_pdm_runner.build_official_scoring_components()


def _score_scene(job):
    """Official simulate + score of each candidate in its own [PDM-Closed, candidate] call."""
    from navsim.common.dataclasses import Trajectory
    from navsim.evaluate.pdm_score import transform_trajectory, get_trajectory_as_array
    from navsim.planning.simulation.planner.pdm_planner.utils.pdm_enums import MultiMetricIndex, WeightedMetricIndex
    from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

    from independent_examiner.stage2_trajectory_extraction.trajectory_extractor import _simulate_and_score

    k, mc_path, cands = job
    comp = _W["components"]
    with lzma.open(mc_path, "rb") as f:
        mc = pickle.load(f)
    sampling = comp.simulator.proposal_sampling
    raw_sampling = TrajectorySampling(time_horizon=4, interval_length=0.5)
    subs, sims, closed = [], [], None
    for c in cands:
        traj = Trajectory(np.asarray(c, dtype=np.float64), raw_sampling)
        states = get_trajectory_as_array(transform_trajectory(traj, mc.ego_state), sampling, mc.ego_state.time_point)
        _, sim, scores = _simulate_and_score(mc, states, comp)
        m, w = comp.scorer._multi_metrics, comp.scorer._weighted_metrics
        subs.append([m[MultiMetricIndex.NO_COLLISION, 1], m[MultiMetricIndex.DRIVABLE_AREA, 1], w[WeightedMetricIndex.PROGRESS, 1],
                     w[WeightedMetricIndex.TTC, 1], w[WeightedMetricIndex.COMFORTABLE, 1], w[WeightedMetricIndex.DRIVING_DIRECTION, 1], scores[1]])
        sims.append(sim[1])
        closed = scores[0]
    return k, np.array(subs), np.array(sims), closed


def score(args) -> None:
    from case1_navsim.benchmark import navsim_pdm_runner
    from case1_navsim.benchmark.run_general_eval import load_config, resolve_split

    final = CAND / f"{PLANNER}_scored.npz"
    if final.exists():
        print(f"[score] {final} exists, skipped")
        return
    with np.load(CAND / f"{PLANNER}.npz") as z:
        tokens, reg = [str(t) for t in z["tokens"]], z["reg"]
    mc_loader = navsim_pdm_runner.load_metric_cache_loader(Path(resolve_split(load_config(), SPLIT).metric_cache_path))
    n = len(tokens)
    subs = np.full((n, 20, len(SUBSCORES)), np.nan)
    sims = np.zeros((n, 20, 41, 11), np.float64)  # float64: global UTM coordinates (~4e6 m) lose up to 0.25 m in float32
    closed = np.full(n, np.nan)
    finished = np.zeros(n, bool)
    partial = CAND / f".partial_{PLANNER}_scored.npz"
    if partial.exists():
        with np.load(partial) as z:
            if [str(t) for t in z["tokens"]] == tokens:
                finished, subs, sims, closed = z["finished"].copy(), z["subs"].copy(), z["sims"].copy(), z["closed"].copy()
                print(f"[score] resuming: {int(finished.sum())}/{n} done")
    jobs = [(k, mc_loader.metric_cache_paths[tokens[k]], reg[k]) for k in range(n) if not finished[k]]
    t0, done = time.time(), 0
    with Pool(args.workers, initializer=_init_worker) as pool:
        for k, s, sim, c in pool.imap_unordered(_score_scene, jobs, chunksize=2):
            subs[k], sims[k], closed[k], finished[k] = s, sim, c, True
            done += 1
            if done % 100 == 0 or done == len(jobs):
                el = time.time() - t0
                print(f"[score] {done}/{len(jobs)} ({el:.0f}s, eta {el / done * (len(jobs) - done):.0f}s)", flush=True)
            if done % CHECKPOINT_EVERY == 0:
                _atomic_savez(partial, tokens=np.array(tokens), finished=finished, subs=subs, sims=sims, closed=closed)
    if not finished.all():
        sys.exit("[score] missing scenes after the pool finished")
    np.savez(final, tokens=np.array(tokens), subs=subs, sims=sims, closed=closed, subscore_names=np.array(SUBSCORES))
    partial.unlink(missing_ok=True)


# --- select -----------------------------------------------------------------------------
def selections(cls: np.ndarray, subs: np.ndarray):
    """{source: (S,) candidate index}. Candidates ranked by the classifier; ties in the target broken by that rank."""
    order = np.argsort(-cls, axis=1, kind="stable")
    col = {n: i for i, n in enumerate(SUBSCORES)}
    targets = {
        "pdms": subs[..., col["pdms"]],
        "safe": subs[..., col["no_collision"]] * subs[..., col["drivable_area_compliance"]] * subs[..., col["time_to_collision"]],
    }
    out = {"dd_k1": order[:, 0]}
    rows = np.arange(len(cls))[:, None]
    for name, t in targets.items():
        ranked = t[rows, order]  # (S, 20) target in classifier order
        for k in DOSES[1:]:
            best = np.argmax(ranked[:, :k], axis=1)  # first max = best classifier rank among ties
            out[f"dd_{name}_k{k}"] = order[np.arange(len(cls)), best]
    return out


def select(args) -> None:
    with np.load(CAND / f"{PLANNER}.npz") as z:
        tokens, reg, cls = [str(t) for t in z["tokens"]], z["reg"], z["cls"]
    with np.load(CAND / f"{PLANNER}_scored.npz") as z:
        assert [str(t) for t in z["tokens"]] == tokens
        subs, sims, closed = z["subs"], z["sims"], z["closed"]
    main_inputs = MAIN / "inputs"
    with np.load(main_inputs / "trajectories" / "human.npz") as z:
        idx = {str(t): i for i, t in enumerate(z["tokens"])}
        rows = [idx[t] for t in tokens]
        human = {k: z[k][rows] for k in z.files}
    tdir = OUT / "inputs" / "trajectories"
    tdir.mkdir(parents=True, exist_ok=True)
    np.savez(tdir / "human.npz", **human)
    ctx = OUT / "inputs" / "scene_context"
    if not ctx.exists():
        ctx.symlink_to(main_inputs / "scene_context")
    gdir = OUT / "general"
    gdir.mkdir(exist_ok=True)
    with open(RESULTS_ROOT / "general_eval_full" / PLANNER / "per_scene.csv") as f:
        main_ge = {r["scene_token"]: r for r in csv.DictReader(f)}
    sel = selections(cls, subs)
    n = np.arange(len(tokens))
    summary = {}
    for src, ci in sel.items():
        np.savez(tdir / f"{src}.npz", tokens=np.array(tokens), raw_poses=reg[n, ci].astype(np.float64), raw_dt=np.full(len(tokens), 0.5),
                 sim_states=sims[n, ci].astype(np.float64), initial_states=human["initial_states"], pdms=subs[n, ci, -1], pdm_closed_pdms=closed)
        with open(gdir / f"{src}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scene_token", "log_name", "candidate"] + list(SUBSCORES))
            for k, t in enumerate(tokens):
                w.writerow([t, main_ge[t]["log_name"], int(ci[k])] + [float(x) for x in subs[k, ci[k]]])
        summary[src] = {s: float(np.mean(subs[n, ci, j])) for j, s in enumerate(SUBSCORES)}
        summary[src]["changed_vs_dd"] = float(np.mean(ci != sel["dd_k1"]))
    # sanity: dd_k1 must reproduce the official general_eval PDMS of DiffusionDrive on these scenes
    ref = np.array([float(main_ge[t]["pdms"]) for t in tokens])
    gap = np.abs(subs[n, sel["dd_k1"], -1] - ref)
    summary["_sanity_dd_k1_vs_general_eval"] = {"max_abs_pdms_diff": float(gap.max()), "scenes_diff_gt_1e-6": int((gap > 1e-6).sum())}
    with open(OUT / "selection_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    # perturbations of `human` are reused from the main run (same metric definition)
    pdir = OUT / "inputs" / "perturbation"
    pdir.mkdir(parents=True, exist_ok=True)
    with np.load(main_inputs / "perturbation" / "human.npz") as z:
        pidx = {str(t): i for i, t in enumerate(z["tokens"])}
        prow = [pidx[t] for t in tokens]
        hp = {k: (z[k][prow] if z[k].shape[:1] == (len(pidx),) else z[k]) for k in z.files}
    np.savez_compressed(pdir / "human.npz", **hp)
    shutil.copy(main_inputs / "perturbation" / "perturbation_metadata.json", pdir / "main_run_perturbation_metadata.json")
    for src, v in summary.items():
        print(src, json.dumps(v))


def main() -> None:
    global OUT, CAND, MAX_SCENES
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default=None, help="development only: write somewhere else")
    parser.add_argument("--max-scenes", type=int, default=None, help="development only")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("dump")
    s = sub.add_parser("score")
    s.add_argument("--workers", type=int, default=7)
    sub.add_parser("select")
    args = parser.parse_args()
    if args.out_dir:
        OUT = Path(args.out_dir)
        CAND = OUT / "candidates"
    MAX_SCENES = args.max_scenes
    {"dump": dump, "score": score, "select": select}[args.cmd](args)


if __name__ == "__main__":
    main()
