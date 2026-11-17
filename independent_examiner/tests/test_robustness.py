"""Supplementary robustness analyses: aggregation, tail statistics, competence gate, log bootstrap.

Run:  PYTHONPATH=. python -m pytest goal_exam/tests -q
"""

from __future__ import annotations

import numpy as np

from independent_examiner.stage8_scoring.robustness import (
    _aggregate,
    _cvar,
    _mean,
    _tail_rate,
    competence_mask,
    log_bootstrap_weights,
    separable_groups,
)


def items(**metrics):
    """metric -> list of per-family arrays."""
    return [{"metric": m, "family": f"f{i}", "values": np.asarray(v, float)} for m, fams in metrics.items() for i, v in enumerate(fams)]


def test_aggregate_matches_goal_score_rule():
    # metric a: families equally weighted (0.2 and 0.6 -> 0.4); metric b: 0.8; goal = mean(0.4, 0.8)
    it = items(a=[[0.2, 0.2, np.nan], [0.6]], b=[[0.8, 0.8]])
    assert np.isclose(_aggregate(it, _mean), 60.0)


def test_aggregate_scene_mask_and_empty_family():
    it = items(a=[[0.0, 1.0], [0.5, np.nan]])
    # mask keeps only scene 1: family 0 -> 1.0, family 1 has nothing left and is skipped
    assert np.isclose(_aggregate(it, _mean, scene_mask=np.array([False, True])), 100.0)


def test_cvar_and_tail_rate():
    x = np.linspace(0.0, 0.99, 100)
    assert np.isclose(_cvar(0.1)(x, None), x[:10].mean())
    assert np.isclose(_tail_rate(0.1)(x, None), 0.10)
    # bootstrap multiplicities: duplicating the worst scene lowers CVaR
    w = np.ones(100)
    w[0] = 5
    assert _cvar(0.1)(x, w) < _cvar(0.1)(x, None)


def test_competence_mask():
    sub = {"no_collision": np.array([1, 1, 0, 1.0]), "drivable_area_compliance": np.array([1, 1, 1, 0.0]), "ego_progress": np.array([0.9, 0.4, 0.9, 0.9])}
    assert competence_mask(sub, 0.5).tolist() == [True, False, False, False]


def test_log_bootstrap_resamples_whole_logs():
    logs = ["a", "a", "b", "c", "c", "c"]
    w = log_bootstrap_weights(logs, 50, seed=0)
    assert w.shape == (50, 6)
    # scenes of one log always share a weight; total = number of scenes of the drawn logs
    assert np.all(w[:, 0] == w[:, 1]) and np.all(w[:, 3] == w[:, 5])
    assert np.all(w.sum(axis=1) > 0)


def test_separable_groups():
    rng = np.random.default_rng(0)
    draws = {"hi": 10 + rng.normal(0, 0.1, 500), "mid1": 5 + rng.normal(0, 1, 500), "mid2": 5.2 + rng.normal(0, 1, 500), "lo": rng.normal(0, 0.1, 500)}
    pts = {k: float(v.mean()) for k, v in draws.items()}
    assert separable_groups(pts, draws) == [["hi"], ["mid2", "mid1"], ["lo"]]
