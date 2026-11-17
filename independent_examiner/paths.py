"""
independent_examiner/paths.py

Where the Independent Examiner reads its case-specific inputs and writes its results. The examiner itself is
benchmark-agnostic; the defaults point at the NAVSIM case study (case1_navsim/). Override with environment variables
to run the same pipeline on another case:

    IE_RESULTS_ROOT       quantitative results (exams, evidence, reports, ...)   default case1_navsim/results/quantitative
    IE_QUALITATIVE_ROOT   figures / report cards                                  default case1_navsim/results/qualitative
    IE_PLANNER_CARDS      planner training cards (stage 1 input)                  default case1_navsim/planners/training_cards
    IE_TOKEN_LOG_MAP      scene token -> log map (stage 5 log split)              default case1_navsim/dataset/navtest_token_log_map.json
    IE_CONFIG             goal/bank/scenario definition version                   default v1 (stage1_goal_definition/);
                          v2 = stage1_goal_definition/v2/ (v1 safety + progress gate);
                          v2 evidence lives in <results dir>_v2
"""

from __future__ import annotations

import os
from pathlib import Path

IE_ROOT = Path(__file__).resolve().parent
REPO_ROOT = IE_ROOT.parent
CASE_ROOT = REPO_ROOT / "case1_navsim"


def _env_path(name: str, default: Path) -> Path:
    return Path(os.environ[name]).resolve() if os.environ.get(name) else default


RESULTS_ROOT = _env_path("IE_RESULTS_ROOT", CASE_ROOT / "results" / "quantitative")
QUALITATIVE_ROOT = _env_path("IE_QUALITATIVE_ROOT", CASE_ROOT / "results" / "qualitative")
PLANNER_CARDS_DIR = _env_path("IE_PLANNER_CARDS", CASE_ROOT / "planners" / "training_cards")
TOKEN_LOG_MAP = _env_path("IE_TOKEN_LOG_MAP", CASE_ROOT / "dataset" / "navtest_token_log_map.json")

STAGE1_DIR = IE_ROOT / "stage1_goal_definition"
IE_CONFIG = os.environ.get("IE_CONFIG", "v1")
STAGE1_CONFIG_DIR = STAGE1_DIR if IE_CONFIG == "v1" else STAGE1_DIR / IE_CONFIG
RESULTS_SUFFIX = "" if IE_CONFIG == "v1" else "_" + IE_CONFIG.replace("/", "_")
STAGE5_DIR = IE_ROOT / "stage5_calibration"
STAGE6_DIR = IE_ROOT / "stage6_exam_composition"
STAGE9_DIR = IE_ROOT / "stage9_exam_quality"
EXAMS_DIR = RESULTS_ROOT / "goal_exam" / "exams"  # composed / frozen exams are split-independent
