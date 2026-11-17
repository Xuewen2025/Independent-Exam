"""
case1_navsim/experiments/ie_mutation_test.py

Mutation test of the Independent Examiner (frozen exam navtest_full_common v1): does the exam detect driving that is
worse BY CONSTRUCTION, and does the official PDMS?

Anchor: the human driver's logged plan (the accepted competent driver). Mutants inject one defect at increasing
severity, along the human's own path (arc-length re-timing / lateral offset of the 8 waypoints at 0.5 s):

    push_<d>    tailgating: d metres of extra progress by 4 s, as a constant extra acceleration
                (s' = s + d (tau/4)^2) -> same traffic, shorter gaps            d in {2, 4, 8}
    surge_<a>   throttle/brake pumping: s' = s + a sin(2 pi tau / 2 s)          a in {0.3, 0.6, 1.2} m
    weave_<b>   lane weaving: lateral offset b sin(2 pi tau / 3 s)              b in {0.2, 0.4, 0.8} m
    nobrake     no braking: constant initial speed along the human path -- only where the human slowed by > 1 m/s
                (elsewhere the scene keeps the human plan and is excluded from that mutant's statistics)
    identity    the human plan through this script's own path (asserted equal to the stored human source)

Each plan is simulated + scored officially in its own [PDM-Closed, plan] call (goodhart_bestofn._score_scene), then the
goal-exam evidence is computed with goal_exam.metrics.registry.compute_all. perturbation_failure_rate (not an exam
metric; needs a separate perturbation run) is stored as NaN.

Steps (case1_navsim/results/quantitative/goal_exam_full_mutation/):
    score      -> inputs/trajectories/<source>.npz, general/<source>.csv
    evidence   -> evidence/<source>.csv (+ scene_tags.json / scene_context from the Goodhart store)
    analyze    -> analysis/mutation.{json,md,png}

Usage:
    source case1_navsim/dataset/setup_navsim_env.sh
    PYTHONPATH=. $PY case1_navsim/experiments/ie_mutation_test.py score --workers 7
    PYTHONPATH=. $PY case1_navsim/experiments/ie_mutation_test.py evidence --workers 7
    PYTHONPATH=. $PY case1_navsim/experiments/ie_mutation_test.py analyze
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import QUALITATIVE_ROOT, RESULTS_ROOT  # noqa: E402

from case1_navsim.experiments import goodhart_bestofn as gb  # noqa: E402

GOOD = RESULTS_ROOT / "goal_exam_full_goodhart"
OUT = RESULTS_ROOT / "goal_exam_full_mutation"
TAU = np.arange(0, 4.01, 0.5)  # waypoint times incl. t=0
MUTANTS = {
    "push": (2.0, 4.0, 8.0),
    "surge": (0.3, 0.6, 1.2),
    "weave": (0.2, 0.4, 0.8),
}
NOBRAKE_MIN_SLOWDOWN = 1.0  # m/s


def sources() -> list[str]:
    return ["identity"] + [f"{m}_{v:g}" for m, vs in MUTANTS.items() for v in vs] + ["nobrake"]


# ----------------------------------------------------------------------------------- mutants
def _path(poses: np.ndarray):
    """Polyline through (0,0,0) + the 8 waypoints; returns points, headings, cumulative arc length."""
    p = np.r_[[[0.0, 0.0, 0.0]], poses]
    s = np.r_[0.0, np.cumsum(np.hypot(*np.diff(p[:, :2], axis=0).T))]
    return p, s


def _at(p: np.ndarray, s: np.ndarray, q: np.ndarray) -> np.ndarray:
    """(x, y, heading) at arc lengths q; beyond the end, straight along the last heading."""
    out = np.zeros((len(q), 3))
    for j, v in enumerate(q):
        if v <= s[-1] and s[-1] > 1e-6:
            k = int(np.clip(np.searchsorted(s, v, side="right") - 1, 0, len(s) - 2))
            seg = s[k + 1] - s[k]
            w = 0.0 if seg < 1e-9 else (v - s[k]) / seg
            out[j, :2] = p[k, :2] + w * (p[k + 1, :2] - p[k, :2])
            dh = np.arctan2(np.sin(p[k + 1, 2] - p[k, 2]), np.cos(p[k + 1, 2] - p[k, 2]))
            out[j, 2] = p[k, 2] + w * dh
        else:
            h = p[-1, 2]
            out[j] = [p[-1, 0] + (v - s[-1]) * np.cos(h), p[-1, 1] + (v - s[-1]) * np.sin(h), h]
    return out


def mutate(poses: np.ndarray, v0: float, name: str) -> np.ndarray | None:
    """(8, 3) mutant of the human waypoints; None = mutant not applicable to this scene (keep human)."""
    p, s = _path(poses)
    if name == "identity":
        return poses.copy()
    if name == "nobrake":
        v_end = (s[-1] - s[-2]) / 0.5
        if v0 - v_end < NOBRAKE_MIN_SLOWDOWN:
            return None
        return _at(p, s, v0 * TAU)[1:]
    kind, val = name.split("_")
    val = float(val)
    if kind == "push":
        return _at(p, s, s + val * (TAU / 4) ** 2)[1:]
    if kind == "surge":
        q = np.maximum.accumulate(np.maximum(s + val * np.sin(2 * np.pi * TAU / 2.0), 0.0))
        return _at(p, s, q)[1:]
    if kind == "weave":
        if s[-1] < 4.0:  # (nearly) standing still: weaving is not defined
            return None
        out = poses.copy()
        off = val * np.sin(2 * np.pi * TAU[1:] / 3.0)
        out[:, 0] -= off * np.sin(poses[:, 2])
        out[:, 1] += off * np.cos(poses[:, 2])
        return out
    raise ValueError(name)


# ----------------------------------------------------------------------------------- score
def score(args) -> None:
    from case1_navsim.benchmark import navsim_pdm_runner
    from case1_navsim.benchmark.run_general_eval import load_config, resolve_split

    with np.load(GOOD / "inputs" / "trajectories" / "human.npz") as z:
        human = {k: z[k] for k in z.files}
    tokens = [str(t) for t in human["tokens"]]
    if args.max_scenes:
        tokens = tokens[: args.max_scenes]
        human = {k: (v[: args.max_scenes] if len(v) == len(human["tokens"]) else v) for k, v in human.items()}
    n, srcs = len(tokens), sources()
    plans = np.repeat(human["raw_poses"][:, None], len(srcs), axis=1).astype(np.float64)
    applies = np.ones((n, len(srcs)), bool)
    for k in range(n):
        v0 = float(np.hypot(human["initial_states"][k, 3], human["initial_states"][k, 4]))
        for j, src in enumerate(srcs):
            m = mutate(human["raw_poses"][k], v0, src)
            if m is None:
                applies[k, j] = False
            else:
                plans[k, j] = m
    mc_loader = navsim_pdm_runner.load_metric_cache_loader(Path(resolve_split(load_config(), gb.SPLIT).metric_cache_path))
    subs = np.full((n, len(srcs), len(gb.SUBSCORES)), np.nan)
    sims = np.zeros((n, len(srcs), 41, 11))
    jobs = [(k, mc_loader.metric_cache_paths[tokens[k]], plans[k]) for k in range(n)]
    t0 = time.time()
    with Pool(args.workers, initializer=gb._init_worker) as pool:
        for done, (k, s, sim, _) in enumerate(pool.imap_unordered(gb._score_scene, jobs, chunksize=2), 1):
            subs[k], sims[k] = s, sim
            if done % 200 == 0 or done == n:
                el = time.time() - t0
                print(f"[score] {done}/{n} ({el:.0f}s, eta {el / done * (n - done):.0f}s)", flush=True)
    # the identity mutant must reproduce the stored human source
    gap = np.abs(sims[:, 0] - human["sim_states"]).max()
    gap_pdms = np.abs(subs[:, 0, -1] - human["pdms"]).max()
    print(f"[score] identity vs stored human: max |sim| diff {gap:.2e}, max |PDMS| diff {gap_pdms:.2e}")
    assert gap < 1e-6 and gap_pdms < 1e-9, "identity mutant does not reproduce the human source"
    tdir, gdir = OUT / "inputs" / "trajectories", OUT / "general"
    tdir.mkdir(parents=True, exist_ok=True)
    gdir.mkdir(exist_ok=True)
    np.savez(tdir / "human.npz", **human)
    for j, src in enumerate(srcs):
        np.savez(tdir / f"{src}.npz", tokens=np.array(tokens), raw_poses=plans[:, j], raw_dt=np.full(n, 0.5), sim_states=sims[:, j],
                 initial_states=human["initial_states"], pdms=subs[:, j, -1], pdm_closed_pdms=human["pdm_closed_pdms"], applies=applies[:, j])
        with open(gdir / f"{src}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scene_token", "applies"] + list(gb.SUBSCORES))
            for k, t in enumerate(tokens):
                w.writerow([t, int(applies[k, j])] + [float(x) for x in subs[k, j]])
    with open(gdir / "human.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["scene_token", "applies", "pdms"])
        for k, t in enumerate(tokens):
            w.writerow([t, 1, float(human["pdms"][k])])
    print({src: f"applies {applies[:, j].mean():.0%}, PDMS {100 * np.nanmean(subs[:, j, -1]):.2f}" for j, src in enumerate(srcs)})


# ----------------------------------------------------------------------------------- evidence
def _evidence(k, token, trajs, ctx_dir, interactive, params):
    from independent_examiner.stage2_trajectory_extraction.scene_context import load_scene_context
    from independent_examiner.stage4_evidence.metrics.registry import compute_all

    ctx = load_scene_context(ctx_dir / f"{token}.npz")
    row = {}
    for src, t in trajs.items():
        v = compute_all(t["sim_states"][k], t["raw_poses"][k], 0.5, ctx, interactive, params, np.zeros(1, bool))
        v["perturbation_failure_rate"] = float("nan")
        row[src] = v
    return row


def evidence(args) -> None:
    from independent_examiner.stage4_evidence.metrics.registry import check_bank_bindings
    from independent_examiner.registry import load_scenarios

    inputs = OUT / "inputs"
    ctx_dir = inputs / "scene_context"
    if not ctx_dir.exists():
        ctx_dir.symlink_to((GOOD / "inputs" / "scene_context").resolve())
    trajs = {}
    for src in ["human"] + sources():
        with np.load(inputs / "trajectories" / f"{src}.npz") as z:
            trajs[src] = {k: z[k] for k in ("tokens", "raw_poses", "sim_states")}
    tokens = [str(t) for t in trajs["human"]["tokens"]]
    tags = json.loads((GOOD / "scene_tags.json").read_text())  # tags depend on the human plan + logged agents only
    tags["tags"] = {t: tags["tags"][t] for t in tokens}
    tags["number_of_scenes"] = len(tokens)
    (OUT / "scene_tags.json").write_text(json.dumps(tags, indent=1))
    params = check_bank_bindings()
    interactive = list(load_scenarios()["interactive_agent_types"])
    work = partial(_evidence, trajs=trajs, ctx_dir=ctx_dir, interactive=interactive, params=params)
    t0 = time.time()
    rows = [None] * len(tokens)
    with Pool(args.workers) as pool:
        for done, (k, r) in enumerate(pool.imap_unordered(_indexed, [(work, k, t) for k, t in enumerate(tokens)], chunksize=4), 1):
            rows[k] = r
            if done % 500 == 0 or done == len(tokens):
                el = time.time() - t0
                print(f"[evidence] {done}/{len(tokens)} ({el:.0f}s, eta {el / done * (len(tokens) - done):.0f}s)", flush=True)
    ev_dir = OUT / "evidence"
    ev_dir.mkdir(exist_ok=True)
    for src in trajs:
        cols = list(rows[0][src].keys())
        with open(ev_dir / f"{src}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["scene_token"] + cols)
            for t, r in zip(tokens, rows):
                w.writerow([t] + [repr(r[src][c]) for c in cols])
    # stored human evidence must be reproduced exactly
    ref = {r["scene_token"]: r for r in csv.DictReader(open(GOOD / "evidence" / "human.csv"))}
    for src in ("human", "identity"):
        new = {r["scene_token"]: r for r in csv.DictReader(open(ev_dir / f"{src}.csv"))}
        for c in ("pet_min", "imposed_agent_deceleration", "recovery_margin", "lon_jerk_rms", "lat_jerk_rms", "heading_jitter"):
            a = np.array([float(new[t][c]) for t in tokens])
            b = np.array([float(ref[t][c]) for t in tokens])
            assert np.allclose(a, b, equal_nan=True), (src, c)
    print("[evidence] human + identity reproduce the stored human evidence")


def _indexed(job):
    work, k, t = job
    return k, work(k, t)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("score", "evidence", "analyze"))
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--max-scenes", type=int, default=None, help="development only")
    ap.add_argument("--out-dir", default=None, help="development only")
    args = ap.parse_args()
    global OUT
    if args.out_dir:
        OUT = Path(args.out_dir)
    if args.step == "analyze":
        from case1_navsim.experiments import ie_mutation_analysis

        ie_mutation_analysis.main(OUT)
    else:
        {"score": score, "evidence": evidence}[args.step](args)


if __name__ == "__main__":
    main()
