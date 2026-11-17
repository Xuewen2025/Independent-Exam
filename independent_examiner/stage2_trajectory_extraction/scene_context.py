"""
independent_examiner/stage2_trajectory_extraction/scene_context.py

Converts the planner-independent part of an official NAVSIM metric cache
into plain numpy arrays, so the deterministic metrics and the scenario
tagger never need navsim/nuPlan objects (or the ~1 s lzma load) again:

  agent_corners  (A, T, 4, 2) float32  footprint corners, global frame, NaN where absent
  agent_types    (A,)         str      nuPlan TrackedObjectType name
  agent_tokens   (A,)         str
  ego_dims       [front_length, rear_length, width]  (rear-axle referenced)
  dt_s           float        observation sampling interval (0.1 s)

T covers the official forecast window (0..4.9 s @ 10 Hz). Agents are the
logged, NON-REACTIVE tracks of the metric cache's PDMObservation, i.e.
exactly what the official scorer collides against. Traffic-light
pseudo-objects are dropped; agents never within `keep_radius_m` of the
initial ego position are dropped to bound file size.

IMPORTANT (environment): `build_scene_context` needs navsim objects ->
`navsim` env. `load_scene_context` is pure numpy.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import numpy as np

CONTEXT_VERSION = 1


def build_scene_context(metric_cache, keep_radius_m: float = 120.0) -> Dict[str, Any]:
    obs = metric_cache.observation
    num_t = len(obs._global_to_local_idcs)  # official number of observation samples
    unique = obs.unique_objects
    red_light = obs.red_light_token
    ego = metric_cache.ego_state
    ex, ey = ego.rear_axle.x, ego.rear_axle.y

    tokens = sorted(tok for tok in unique if red_light not in tok)
    index = {tok: i for i, tok in enumerate(tokens)}
    corners = np.full((len(tokens), num_t, 4, 2), np.nan, dtype=np.float64)
    for t in range(num_t):
        occ = obs[t]
        for tok in occ.tokens:
            i = index.get(tok)
            if i is None:
                continue
            coords = np.asarray(occ[tok].exterior.coords, dtype=np.float64)
            if coords.shape[0] != 5:
                raise ValueError(f"agent {tok} footprint is not a box ({coords.shape[0]} coords)")
            corners[i, t] = coords[:4]

    centers = np.nanmean(corners, axis=2)  # (A, T, 2)
    with np.errstate(invalid="ignore"):
        dist = np.hypot(centers[..., 0] - ex, centers[..., 1] - ey)
    keep = np.nanmin(np.where(np.isnan(dist), np.inf, dist), axis=1) <= keep_radius_m

    params = ego.car_footprint.vehicle_parameters
    return {
        "context_version": CONTEXT_VERSION,
        "agent_corners": corners[keep].astype(np.float32),
        "agent_types": np.array([unique[tok].tracked_object_type.name for tok in tokens], dtype=object)[keep].astype(str),
        "agent_tokens": np.array(tokens, dtype=object)[keep].astype(str),
        "collided_tokens": np.array(list(obs.collided_track_ids), dtype=str),
        "ego_dims": np.array([params.front_length, params.rear_length, params.width], dtype=np.float64),
        "dt_s": np.float64(obs._sample_interval),
    }


def save_scene_context(context: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **context)


def load_scene_context(path: Path) -> Dict[str, Any]:
    with np.load(path, allow_pickle=False) as data:
        ctx = {k: data[k] for k in data.files}
    if int(ctx["context_version"]) != CONTEXT_VERSION:
        raise ValueError(f"{path}: scene context version {int(ctx['context_version'])} != {CONTEXT_VERSION}")
    ctx["agent_corners"] = ctx["agent_corners"].astype(np.float64)
    ctx["dt_s"] = float(ctx["dt_s"])
    return ctx
