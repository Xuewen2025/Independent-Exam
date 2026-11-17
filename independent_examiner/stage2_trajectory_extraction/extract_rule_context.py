"""
independent_examiner/stage2_trajectory_extraction/extract_rule_context.py

IE v2, stage 2: the planner-independent road / rule context of every scene, for the rule_compliance goal and the
replanning-consistency comfort metrics. Converted once into plain numpy (shapely WKB), so stage 3-4 never need nuPlan:

  lane_wkb, lane_off        lane and lane-connector polygons within `radius_m` of ego at t=0 (WKB, concatenated)
  base_xy, base_off         their baseline paths (centerlines), resampled to ~1 m, global frame
  lane_kind                 0 = lane, 1 = lane connector (intersection)
  lane_id                   map object id
  speed_limit               posted limit [m/s], NaN where the map has none
  red                       (n_lanes, 9) bool: connector shows red at t = 0, 0.5, ..., 4.0 s (logged status)
  drivable_wkb              union of the drivable area (the metric cache's PDM drivable map), WKB
  prev_token                the log frame 0.5 s earlier ('' when absent or > 0.6 s earlier)

Usage (navsim env):
    source case1_navsim/dataset/setup_navsim_env.sh
    IE_CONFIG=v2 PYTHONPATH=. python independent_examiner/stage2_trajectory_extraction/extract_rule_context.py --split navtest_full
Output: <v2 results dir>/inputs/rule_context/<token>.npz
"""

from __future__ import annotations

import argparse
import json
import lzma
import os
import pickle
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import shapely

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from independent_examiner.paths import TOKEN_LOG_MAP  # noqa: E402
from independent_examiner.registry import SPLITS, goal_exam_results_dir  # noqa: E402

RULE_CONTEXT_VERSION = 1
N_FUTURE = 9  # t = 0 .. 4 s at 2 Hz


@lru_cache(maxsize=8)
def _map(location: str):
    from nuplan.common.maps.nuplan_map.map_factory import get_maps_api

    return get_maps_api(os.environ["NUPLAN_MAPS_ROOT"], "nuplan-maps-v1.0", location)


@lru_cache(maxsize=2)
def _log(log_name: str):
    with open(Path(os.environ["OPENSCENE_DATA_ROOT"]) / "navsim_logs" / "test" / f"{log_name}.pkl", "rb") as f:
        frames = pickle.load(f)
    return frames, {fr["token"]: i for i, fr in enumerate(frames)}


def _resample(xy: np.ndarray, step: float = 1.0) -> np.ndarray:
    seg = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    s = np.r_[0.0, np.cumsum(seg)]
    if s[-1] < step:
        return xy[[0, -1]]
    q = np.r_[np.arange(0.0, s[-1], step), s[-1]]
    return np.c_[np.interp(q, s, xy[:, 0]), np.interp(q, s, xy[:, 1])]


def build_rule_context(token: str, log_name: str, mc_path: str, radius_m: float = 80.0) -> dict:
    from nuplan.common.actor_state.state_representation import Point2D
    from nuplan.common.maps.maps_datatypes import SemanticMapLayer

    frames, index = _log(log_name)
    i = index[token]
    fr = frames[i]
    x, y = (float(v) for v in fr["ego2global_translation"][:2])
    objs = _map(fr["map_location"]).get_proximal_map_objects(Point2D(x, y), radius_m, [SemanticMapLayer.LANE, SemanticMapLayer.LANE_CONNECTOR])
    red_by_t = []
    for k in range(N_FUTURE):
        f = frames[i + k] if i + k < len(frames) else None
        red_by_t.append({str(c) for c, r in (f["traffic_lights"] if f else []) if r})
    wkb, base, kind, ids, limit, red = [], [], [], [], [], []
    for layer, code in ((SemanticMapLayer.LANE, 0), (SemanticMapLayer.LANE_CONNECTOR, 1)):
        for o in objs[layer]:
            wkb.append(shapely.to_wkb(o.polygon))
            base.append(_resample(np.array([[p.x, p.y] for p in o.baseline_path.discrete_path])))
            kind.append(code)
            ids.append(str(o.id))
            limit.append(np.nan if o.speed_limit_mps is None else float(o.speed_limit_mps))
            red.append([str(o.id) in red_by_t[k] for k in range(N_FUTURE)])
    with lzma.open(mc_path, "rb") as f:
        mc = pickle.load(f)
    drivable = shapely.union_all(list(mc.drivable_area_map._geometries))
    prev = ""
    if i > 0 and 0 < fr["timestamp"] - frames[i - 1]["timestamp"] <= 600_000:
        prev = frames[i - 1]["token"]
    lens = np.array([len(w) for w in wkb], dtype=np.int64)
    blen = np.array([len(b) for b in base], dtype=np.int64)
    return {
        "rule_context_version": np.int64(RULE_CONTEXT_VERSION),
        "lane_wkb": np.frombuffer(b"".join(wkb), dtype=np.uint8),
        "lane_off": np.r_[0, np.cumsum(lens)],
        "base_xy": np.concatenate(base).astype(np.float64) if base else np.zeros((0, 2)),
        "base_off": np.r_[0, np.cumsum(blen)],
        "lane_kind": np.array(kind, dtype=np.int8),
        "lane_id": np.array(ids, dtype=str),
        "speed_limit": np.array(limit, dtype=np.float64),
        "red": np.array(red, dtype=bool).reshape(-1, N_FUTURE),
        "drivable_wkb": np.frombuffer(shapely.to_wkb(drivable), dtype=np.uint8),
        "prev_token": np.array(prev),
    }


def load_rule_context(path: Path) -> dict:
    """Decoded rule context: shapely lane polygons, baselines, drivable area."""
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    if int(d["rule_context_version"]) != RULE_CONTEXT_VERSION:
        raise RuntimeError(f"{path}: rule context version {int(d['rule_context_version'])}, expected {RULE_CONTEXT_VERSION}")
    raw = d["lane_wkb"].tobytes()
    off = d["lane_off"]
    d["lanes"] = np.array([shapely.from_wkb(raw[off[k]:off[k + 1]]) for k in range(len(off) - 1)], dtype=object)
    bo = d["base_off"]
    d["baselines"] = [d["base_xy"][bo[k]:bo[k + 1]] for k in range(len(bo) - 1)]
    d["drivable"] = shapely.from_wkb(d["drivable_wkb"].tobytes())
    d["prev_token"] = str(d["prev_token"])
    return d


def _job(args):
    token, log_name, mc_path, out = args
    path = out / f"{token}.npz"
    if path.exists():
        return token
    np.savez_compressed(path, **build_rule_context(token, log_name, mc_path))
    return token


def main() -> None:
    from navsim.common.dataloader import MetricCacheLoader

    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=SPLITS, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--metric-cache", default=os.path.join(os.environ.get("NAVSIM_EXP_ROOT", ""), "metric_cache_navtest_full"))
    args = ap.parse_args()
    store = goal_exam_results_dir(args.split)
    out = store / "inputs" / "rule_context"
    out.mkdir(parents=True, exist_ok=True)
    with np.load(store / "inputs" / "trajectories" / "human.npz") as z:
        tokens = [str(t) for t in z["tokens"]]
    t2l = json.load(open(TOKEN_LOG_MAP))["token_to_log"]
    mcp = MetricCacheLoader(Path(args.metric_cache)).metric_cache_paths
    jobs = sorted(((t, t2l[t], str(mcp[t]), out) for t in tokens), key=lambda j: j[1])  # by log: the log cache hits
    with Pool(args.workers) as pool:
        for n, _ in enumerate(pool.imap(_job, jobs, chunksize=16)):
            if n % 1000 == 0:
                print(f"[rule_context] {n}/{len(jobs)}", flush=True)
    meta = {"rule_context_version": RULE_CONTEXT_VERSION, "number_of_scenes": len(tokens), "radius_m": 80.0,
            "sources": ["nuPlan map v1.0 (lanes, lane connectors, speed limits)", "OpenScene log traffic_lights (2 Hz)",
                        "metric cache drivable_area_map"]}
    (out / "rule_context_metadata.json").write_text(json.dumps(meta, indent=1))
    print(f"[rule_context] wrote {len(tokens)} scenes to {out}")


if __name__ == "__main__":
    main()
