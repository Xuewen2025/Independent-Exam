"""
independent_examiner/stage6_exam_composition/redundancy_analyzer.py -- Stage 4: semantic + empirical redundancy.

  R_semantic   LLM judgement for EVERY unordered candidate pair (score in
               [0,1] + a closed-set relation + reason). Relations in
               HARD_REDUNDANCY_RELATIONS (identical / deterministic /
               near-deterministic transformation) are a HARD constraint:
               such a pair may not both enter the common exam.
  R_empirical  |Spearman rho| of per-scene values on the reference
               population (independent_examiner/stage4_evidence/compute_empirical_redundancy.py). SOFT
               constraint / tie-breaker only: it never overrides facet
               coverage and never removes a metric of another
               measurement family.

Selection priority (user decision, phase 2):
    training decontamination > facet coverage > method diversity > empirical non-redundancy

Both matrices are kept separately (never blended into one R*).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from independent_examiner.stage6_exam_composition.llm_client import LLMClient, parse_json_object
from independent_examiner.stage6_exam_composition.prompt_builder import redundancy_messages
from independent_examiner.stage6_exam_composition.schema import HARD_REDUNDANCY_RELATIONS, pair_key, validate_redundancy
from independent_examiner.registry import EvidenceItem, GoalSpec


class EmpiricalRedundancyError(RuntimeError):
    pass


def analyze_semantic_redundancy(client: LLMClient, goal: GoalSpec, candidates: Sequence[EvidenceItem]) -> Dict[str, Dict[str, Any]]:
    resp = client.chat(redundancy_messages(goal, candidates), call_name=f"redundancy_{goal.name}")
    out = validate_redundancy(parse_json_object(resp.content, "redundancy"), goal.name, {c.metric_name for c in candidates})
    for entry in out.values():
        entry["hard_conflict"] = entry["relation"] in HARD_REDUNDANCY_RELATIONS
        entry["llm_log"] = str(resp.log_path)
    return out


def load_empirical_redundancy(path: Optional[Path], goal: str, candidates: Sequence[EvidenceItem]) -> Dict[str, Any]:
    """{"source": path, "pairs": {pair_key: |rho| or None}}; verifies the metric definitions it was computed for."""
    if path is None:
        return {"source": None, "pairs": {}}
    from independent_examiner.stage5_calibration.normalizer import bank_entry_hash

    with open(path) as f:
        data = json.load(f)
    g = data["goals"].get(goal)
    if g is None:
        raise EmpiricalRedundancyError(f"{path}: no entry for goal {goal!r}")
    for it in candidates:
        h = g["bank_entry_sha256"].get(it.metric_name)
        if h is None:
            raise EmpiricalRedundancyError(f"{path}: no empirical values for {it.metric_name}")
        if h != bank_entry_hash(it):
            raise EmpiricalRedundancyError(f"{path}: definition of {it.metric_name} changed; recompute empirical redundancy")
    names = [c.metric_name for c in candidates]
    pairs = {pair_key(a, b): g["pairs"][pair_key(a, b)]["redundancy"] for a in names for b in names if a < b}
    return {"source": str(path), "scene_split": data.get("scene_split"), "number_of_scenes": data.get("number_of_scenes"), "pairs": pairs}


def subset(semantic: Dict[str, Dict[str, Any]], empirical: Dict[str, Any], names: Sequence[str]) -> Dict[str, Any]:
    """The two matrices restricted to `names` (for the ExamSpecification)."""
    keys = [pair_key(a, b) for a in names for b in names if a < b]
    return {
        "semantic": {k: {x: semantic[k][x] for x in ("redundancy", "relation", "reason")} for k in keys},
        "empirical": {k: empirical["pairs"].get(k) for k in keys} if empirical["source"] else {},
        "empirical_source": empirical["source"],
    }
