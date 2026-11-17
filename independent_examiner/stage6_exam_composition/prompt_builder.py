"""
independent_examiner/stage6_exam_composition/prompt_builder.py

Stage 15 prompt structure: one fixed system role + four input sections
(goal definition, planner training card, candidate evidence bank,
scenario registry), followed by ONE reasoning task and its exact JSON
output contract. Inputs are serialized verbatim from the registries --
nothing is paraphrased, so the prompt log is a faithful record of what
the model saw.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence

from independent_examiner.stage6_exam_composition.schema import HARD_REDUNDANCY_RELATIONS, OVERLAP_TYPES, REDUNDANCY_RELATIONS
from independent_examiner.registry import EvidenceItem, GoalSpec, TrainingCard

SYSTEM_ROLE = """You are an autonomous-driving benchmark exam composer.

Your task is to construct a goal-specific examination from a fixed
evidence bank.

You may select metrics and scenarios, but you may not invent new
metrics, new scenarios, or new formulas.

You do not evaluate planner trajectories and you do not assign
driving-performance scores.

Your purpose is to minimize overlap with explicitly optimized training
objectives while maintaining broad coverage of the declared driving
capability.

Output rules: respond with exactly ONE JSON object and nothing else (no
prose, no markdown). Use only metric names and scenario names that
appear in the inputs, spelled exactly as given."""

BANK_FIELDS_FOR_PROMPT = (
    "metric_name",
    "facet",
    "description",
    "formula_or_definition",
    "direction",
    "units",
    "required_signals",
    "measurement_family",
    "lineage_root",
)


def _block(title: str, payload: Any) -> str:
    return f"## {title}\n```json\n{json.dumps(payload, indent=2, sort_keys=False)}\n```"


def goal_payload(goal: GoalSpec) -> Dict[str, Any]:
    return {
        "goal": goal.name,
        "description": goal.description,
        "required_facets": {f: goal.facet_descriptions.get(f, "") for f in goal.active_facets},
        "deferred_facets_not_examinable_yet": goal.deferred_facets,
    }


def bank_payload(items: Sequence[EvidenceItem]) -> List[Dict[str, Any]]:
    return [{k: it.raw.get(k) for k in BANK_FIELDS_FOR_PROMPT} for it in items]


def card_payload(card: TrainingCard) -> Dict[str, Any]:
    return card.raw


def scenario_payload(families: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return {name: {"description": f["description"], "tagging_rule": " ".join(f["rule"].split())} for name, f in families.items()}


def _messages(sections: List[str], task: str, contract: Dict[str, Any]) -> List[Dict[str, str]]:
    user = "\n\n".join(sections + [f"## Task\n{task.strip()}", _block("Required output (JSON schema by example)", contract)])
    return [{"role": "system", "content": SYSTEM_ROLE}, {"role": "user", "content": user}]


def lineage_messages(goal: GoalSpec, card: TrainingCard, candidates: Sequence[EvidenceItem]) -> List[Dict[str, str]]:
    task = f"""
Stage: lineage decontamination (reasoning steps 1-2).
For EVERY candidate metric, judge whether it is identical to, a
deterministic (or near-deterministic) transformation of, or a reward term
derived from, anything the planner was trained or optimized against
according to its training card. Judge lineage, not names: e.g. TTC,
exp(-TTC) and 1[TTC < tau] share one lineage.

Base the judgement ONLY on the training card. Fields marked `unknown` are
unknown -- do not assume they contain any metric. Imitation of logged
human trajectories is NOT the same as optimizing a safety or comfort
metric, although such a metric may share signals with it.

training_overlap_score in [0,1]: 0.0-0.2 low, 0.2-0.5 moderate, 0.5-0.8 high,
0.8-1.0 direct or near-direct overlap.
overlap_type must be one of: {list(OVERLAP_TYPES)}.
decision = "exclude" iff the overlap is direct (identical, deterministic
transformation, or reward term); otherwise "include".
Return one assessment per candidate metric, in any order.
"""
    contract = {
        "goal": goal.name,
        "planner": card.planner,
        "assessments": [
            {
                "metric_name": "<candidate metric_name>",
                "training_overlap_score": 0.0,
                "overlap_type": "<one of the allowed overlap types>",
                "overlapping_training_signal": "<name of the overlapping training objective/loss/metric, or null>",
                "decision": "include | exclude",
                "reason": "<one or two sentences>",
            }
        ],
    }
    sections = [
        _block("Input 1: Goal definition", goal_payload(goal)),
        _block("Input 2: Planner training card", card_payload(card)),
        _block("Input 3: Candidate evidence bank", bank_payload(candidates)),
    ]
    return _messages(sections, task, contract)


def redundancy_messages(goal: GoalSpec, candidates: Sequence[EvidenceItem]) -> List[Dict[str, str]]:
    names = [c.metric_name for c in candidates]
    n_pairs = len(names) * (len(names) - 1) // 2
    task = f"""
Stage: semantic redundancy analysis (reasoning step 3).
For EVERY unordered pair of candidate metrics ({n_pairs} pairs; list each
pair exactly once, in either order, never a metric with itself) estimate
redundancy in [0,1]: how much the two metrics ask essentially the same
question (1.0 = the same evidence, 0.0 = unrelated evidence). Judge from
  - required signals,
  - measurement principle,
  - behavioral interpretation,
  - sensitivity to similar failure modes.
relation must be one of: {list(REDUNDANCY_RELATIONS)}.
Use {list(HARD_REDUNDANCY_RELATIONS)} ONLY when one metric is the same
quantity as, or a (near-)deterministic transformation of, the other
(same definition / underlying signal / measurement principle); such pairs
will never be examined together. Different statistics of a related signal
are "shared_principle" or "partial_overlap", not transformations.
"""
    contract = {
        "goal": goal.name,
        "pairs": [
            {
                "metric_a": "<candidate metric_name>",
                "metric_b": "<another candidate metric_name>",
                "redundancy": 0.0,
                "relation": "<one of the allowed relations>",
                "reason": "<one sentence>",
            }
        ],
    }
    sections = [
        _block("Input 1: Goal definition", goal_payload(goal)),
        _block("Input 3: Candidate evidence bank", bank_payload(candidates)),
    ]
    return _messages(sections, task, contract)


def redundancy_payload(semantic: Dict[str, Dict[str, Any]], empirical: Dict[str, Any], names: Sequence[str]) -> List[Dict[str, Any]]:
    out = []
    for a in names:
        for b in names:
            if a < b:
                key = f"{a}|{b}"
                sem = semantic[key]
                out.append(
                    {
                        "metric_a": a,
                        "metric_b": b,
                        "semantic_redundancy": sem["redundancy"],
                        "semantic_relation": sem["relation"],
                        "hard_conflict_never_together": sem["relation"] in HARD_REDUNDANCY_RELATIONS,
                        "empirical_abs_spearman": empirical["pairs"].get(key) if empirical["source"] else None,
                    }
                )
    return out


def coverage_messages(goal: GoalSpec, candidates: Sequence[EvidenceItem], redundancy: Optional[List[Dict[str, Any]]] = None) -> List[Dict[str, str]]:
    task = """
Stage: facet coverage analysis (reasoning step 4).
For EVERY candidate metric and EVERY required facet, estimate
C(facet, metric) in [0,1]: how strongly the metric provides evidence
about that facet of the goal (1.0 = the metric directly measures this
facet; 0.0 = it is uninformative about it). A metric may partially cover
several facets. Judge from the definition and required signals, not from
the `facet` tag alone.
"""
    contract = {
        "goal": goal.name,
        "coverage": [
            {
                "metric_name": "<candidate metric_name>",
                "facet_scores": {f: 0.0 for f in goal.active_facets},
                "reason": "<one or two sentences>",
            }
        ],
    }
    sections = [
        _block("Input 1: Goal definition", goal_payload(goal)),
        _block("Input 3: Candidate evidence bank", bank_payload(candidates)),
    ]
    if redundancy is not None:
        sections.append(_block("Analysis from previous stages: pairwise redundancy", redundancy))
    return _messages(sections, task, contract)


def scenario_messages(goal: GoalSpec, candidates: Sequence[EvidenceItem], families: Dict[str, Dict[str, Any]]) -> List[Dict[str, str]]:
    task = """
Stage: scenario generalization planning (reasoning step 6).
For EVERY candidate metric, partition the scenario families of the
registry into `include` (families in which the metric is informative)
and `exclude` (families where it is uninformative or degenerate, e.g. an
interaction metric in scenes without interaction). Every family must
appear in exactly one of the two lists. You may not invent families.
Prefer including several families when the metric is informative there,
so the capability is verified across behavioral manifestations.
"""
    contract = {
        "goal": goal.name,
        "assignments": [
            {
                "metric_name": "<candidate metric_name>",
                "include": ["<family>"],
                "exclude": ["<family>"],
                "reason": "<one or two sentences>",
            }
        ],
    }
    sections = [
        _block("Input 1: Goal definition", goal_payload(goal)),
        _block("Input 3: Candidate evidence bank", bank_payload(candidates)),
        _block("Input 4: Scenario registry", scenario_payload(families)),
    ]
    return _messages(sections, task, contract)


def _composition_inputs(goal, survivors, coverage, scenarios, lineage_notes, cards, redundancy=None) -> List[str]:
    analysis = [
        {
            "metric_name": it.metric_name,
            "bank_facet": it.facet,
            "measurement_family": it.measurement_family,
            "lineage_root": it.lineage_root,
            "facet_coverage": coverage[it.metric_name],
            "informative_scenarios": scenarios[it.metric_name],
            "training_overlap": lineage_notes.get(it.metric_name),
        }
        for it in survivors
    ]
    return [
        _block("Input 1: Goal definition", goal_payload(goal)),
        _block("Input 2: Planner training card(s)", [card_payload(c) for c in cards]),
        _block("Input 3: Surviving (decontaminated) candidate evidence", bank_payload(survivors)),
        _block("Analysis from previous stages", analysis),
    ] + ([_block("Analysis from previous stages: pairwise redundancy (survivors)", redundancy)] if redundancy is not None else [])


def compose_common_messages(goal, survivors, coverage, scenarios, lineage_notes, cards, tau_f, redundancy=None) -> List[Dict[str, str]]:
    red_rules = ""
    if redundancy is not None:
        red_rules = """
  6. Never select two metrics whose pair has hard_conflict_never_together = true.
Soft preference (tie-breaker only, lowest priority): among exams that satisfy
rules 1-6 with the same family diversity, prefer the one whose metrics that
cover a common facet (facet_coverage >= tau_f for the same facet) have the
LOWEST empirical_abs_spearman. Empirical correlation never justifies
dropping facet coverage or a metric of a different measurement family.
Priority: training decontamination > facet coverage > method diversity >
empirical non-redundancy."""
    task = f"""
Stage: compose the COMMON goal exam (reasoning steps 3, 5 and 7). The common
exam is identical for all planners whose training cards are given and is
the only part used for cross-planner ranking.
Selection protocol (hard rules -- outputs violating them are rejected):
  1. Select EXACTLY ONE metric per required facet ({list(goal.active_facets)}),
     using its `bank_facet` as `facet`.
  2. The selected metric must have facet_coverage[facet] >= {tau_f}.
  3. Prefer metrics from DIFFERENT measurement families across facets;
     only repeat a family if no alternative satisfies rules 1-2 (and 6).
  4. Use only surviving candidates (direct training lineage already removed).
  5. `scenarios`: a non-empty subset of that metric's informative_scenarios.{red_rules}
Among valid choices prefer broadly applicable metrics with low training
overlap and the broadest informative scenario coverage.
"""
    contract = {
        "common_exam": [{"metric": "<metric_name>", "facet": "<facet>", "scenarios": ["<family>"], "reason": "<why this metric>"}],
        "rationale": "<two or three sentences on the overall composition>",
    }
    return _messages(_composition_inputs(goal, survivors, coverage, scenarios, lineage_notes, cards, redundancy), task, contract)


def compose_common_free_messages(goal, survivors, coverage, scenarios, lineage_notes, cards, k, redundancy=None) -> List[Dict[str, str]]:
    """Stage 19 ablation `skip_coverage_constraints`: no per-facet / tau_f / family rule."""
    task = f"""
Stage: compose the COMMON goal exam (ablation: no coverage constraints).
The common exam is identical for all planners whose training cards are
given. Rules (hard -- outputs violating them are rejected):
  1. Select EXACTLY {k} distinct metrics from the surviving candidates,
     each listed under its own `bank_facet` as `facet`.
  2. Never select two metrics whose pair has hard_conflict_never_together = true.
  3. `scenarios`: a non-empty subset of that metric's informative_scenarios.
Select the metrics you consider the best evidence for the goal.
"""
    contract = {
        "common_exam": [{"metric": "<metric_name>", "facet": "<its bank_facet>", "scenarios": ["<family>"], "reason": "<why this metric>"}],
        "rationale": "<two or three sentences on the overall composition>",
    }
    return _messages(_composition_inputs(goal, survivors, coverage, scenarios, lineage_notes, cards, redundancy), task, contract)


def compose_extension_messages(goal, survivors, coverage, scenarios, lineage_notes, card, common, max_metrics, tau_f, redundancy=None) -> List[Dict[str, str]]:
    task = f"""
Stage: compose the planner-specific INDEPENDENT EXTENSION for planner
`{card.planner}` (Stage 8: anti-gaming and capability verification; it is
reported as supplementary evidence, never used for ranking).
The common exam already contains: {json.dumps(common)}.
Rules (hard -- violations are rejected):
  1. Select between 0 and {max_metrics} metrics that are NOT in the common exam.
  2. Each must have facet_coverage[bank_facet] >= {tau_f}; use its bank_facet as `facet`.
  3. `scenarios`: a non-empty subset of that metric's informative_scenarios.
Prefer metrics with the LOWEST training overlap for this planner and a
measurement family / lineage different from the common-exam metric of the
same facet, so the extension asks a genuinely different question (low
semantic and empirical redundancy with the common exam, when given).
Return an empty list if no candidate adds independent evidence.
"""
    contract = {
        "independent_extension": [{"metric": "<metric_name>", "facet": "<facet>", "scenarios": ["<family>"], "reason": "<why>"}],
        "rationale": "<one or two sentences>",
    }
    return _messages(_composition_inputs(goal, survivors, coverage, scenarios, lineage_notes, [card], redundancy), task, contract)
