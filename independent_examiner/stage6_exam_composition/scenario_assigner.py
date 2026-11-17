"""independent_examiner/stage6_exam_composition/scenario_assigner.py -- Stage 6: A(m_i) subset of S_g (registry families only)."""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from independent_examiner.stage6_exam_composition.llm_client import LLMClient, parse_json_object
from independent_examiner.stage6_exam_composition.prompt_builder import scenario_messages
from independent_examiner.stage6_exam_composition.schema import validate_scenarios
from independent_examiner.registry import EvidenceItem, GoalSpec


def assign_scenarios(
    client: LLMClient,
    goal: GoalSpec,
    candidates: Sequence[EvidenceItem],
    families: Dict[str, Dict[str, Any]],
    min_include: int,
) -> Dict[str, List[str]]:
    resp = client.chat(scenario_messages(goal, candidates, families), call_name=f"scenarios_{goal.name}")
    return validate_scenarios(
        parse_json_object(resp.content, "scenarios"), goal.name, set(families), {c.metric_name for c in candidates}, min_include
    )
