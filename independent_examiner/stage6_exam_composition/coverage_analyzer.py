"""independent_examiner/stage6_exam_composition/coverage_analyzer.py -- Stage 5: facet coverage map C(f, m) (the LLM also sees the Stage 4 redundancy matrix)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from independent_examiner.stage6_exam_composition.llm_client import LLMClient, parse_json_object
from independent_examiner.stage6_exam_composition.prompt_builder import coverage_messages
from independent_examiner.stage6_exam_composition.schema import validate_coverage
from independent_examiner.registry import EvidenceItem, GoalSpec


def analyze_coverage(
    client: LLMClient, goal: GoalSpec, candidates: Sequence[EvidenceItem], redundancy: Optional[List[Dict[str, Any]]] = None
) -> Dict[str, Dict[str, float]]:
    resp = client.chat(coverage_messages(goal, candidates, redundancy), call_name=f"coverage_{goal.name}")
    return validate_coverage(
        parse_json_object(resp.content, "coverage"), goal.name, goal.active_facets, {c.metric_name for c in candidates}
    )
