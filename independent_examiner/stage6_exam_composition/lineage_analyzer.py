"""
independent_examiner/stage6_exam_composition/lineage_analyzer.py -- Stage 3: lineage decontamination.

The LLM classifies every candidate's overlap with the planner's training
card; the EXCLUSION is then decided deterministically in code:

    exclude  <=>  overlap_type in {identical, deterministic_transformation, reward_term}
               or training_overlap_score >= exclude_overlap_score
               or the LLM decided "exclude"
               or (code-only check) the metric name / lineage root literally
                  appears among the card's explicit_metrics / reward_terms.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence

from independent_examiner.stage6_exam_composition.llm_client import LLMClient, parse_json_object
from independent_examiner.stage6_exam_composition.prompt_builder import lineage_messages
from independent_examiner.stage6_exam_composition.schema import DIRECT_OVERLAP_TYPES, validate_lineage
from independent_examiner.registry import EvidenceItem, GoalSpec, TrainingCard


def _norm(s: str) -> str:
    return "".join(ch for ch in str(s).lower() if ch.isalnum())


def card_literal_matches(card: TrainingCard, item: EvidenceItem) -> List[str]:
    listed = [x for k in ("explicit_metrics", "reward_terms") for x in (card.raw.get(k) or []) if isinstance(x, str)]
    names = {_norm(item.metric_name), _norm(item.lineage_root)}
    return [x for x in listed if _norm(x) in names]


def analyze_lineage(
    client: LLMClient, goal: GoalSpec, card: TrainingCard, candidates: Sequence[EvidenceItem], exclude_score: float
) -> Dict[str, Dict[str, Any]]:
    resp = client.chat(lineage_messages(goal, card, candidates), call_name=f"lineage_{goal.name}_{card.planner}")
    llm = validate_lineage(
        parse_json_object(resp.content, "lineage"), goal.name, card.planner, {c.metric_name for c in candidates}
    )
    out = {}
    for item in candidates:
        a = dict(llm[item.metric_name])
        reasons = []
        if a["overlap_type"] in DIRECT_OVERLAP_TYPES:
            reasons.append(f"overlap_type={a['overlap_type']}")
        if a["training_overlap_score"] >= exclude_score:
            reasons.append(f"training_overlap_score>={exclude_score}")
        if a["decision"] == "exclude":
            reasons.append("llm_decision=exclude")
        literal = card_literal_matches(card, item)
        if literal:
            reasons.append(f"card_lists={literal}")
        a["final_decision"] = "exclude" if reasons else "include"
        a["exclusion_rules_triggered"] = reasons
        a["hard_rule_override"] = a["final_decision"] != a["decision"]
        a["llm_log"] = str(resp.log_path)
        out[item.metric_name] = a
    return out
