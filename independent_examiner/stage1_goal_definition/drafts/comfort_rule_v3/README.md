# Parked draft: comfort revision + rule_compliance goal

Drafted 2026-10-28 and parked the same day, because the study now focuses on safety (user decision). Nothing here is used by v1 or v2.

- `goals.yaml`: safety (unchanged), comfort with `replanning_consistency` in place of `oscillation`, and the new `rule_compliance` goal (signal / speed / lane-and-road).
- `banks/comfort.yaml`, `banks/rule_compliance.yaml`: the new metrics. They are implemented in `stage4_evidence/metrics/comfort/consistency.py`, `comfort/lateral_accel.py` and `metrics/rules/`.
- `scenarios.yaml`: the rule_compliance families, with the human-violation filter taken from NAVSIM v2 EPDMS.
- `LITERATURE_rule_compliance.md`: verified sources for the three rule facets.
- The stage 2 rule context (`stage2_trajectory_extraction/extract_rule_context.py`) is already extracted for all 12146 scenes, in `case1_navsim/results/quantitative/goal_exam_full_v2/inputs/rule_context/`.

To resume: `IE_CONFIG=drafts/comfort_rule_v3`. Before scoring, finish the pipeline (calibration, composition, freeze).
