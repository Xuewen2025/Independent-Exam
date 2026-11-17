"""
planners/third_party/_navsim_fork_shims.py

The DiffusionDriveV2 fork adds `pdm_score_para` to `navsim.evaluate.pdm_score`; the
vendored model imports it at module level but only calls it in training / training-time
logging (unreachable at inference, see PROVENANCE.md). We do NOT modify the official
devkit: this shim attaches a function that raises if it is ever called, so no evaluation
can silently use ground-truth scoring inside a planner.
"""

import navsim.evaluate.pdm_score as _pdm_score


def _pdm_score_para_unavailable(*args, **kwargs):
    raise RuntimeError("pdm_score_para (ground-truth PDM scoring) must never run inside a planner at evaluation time")


if not hasattr(_pdm_score, "pdm_score_para"):
    _pdm_score.pdm_score_para = _pdm_score_para_unavailable
