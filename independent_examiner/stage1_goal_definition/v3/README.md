# IE v3 configuration (2026-11-02)

IE v3 = the frozen v1 safety exam (`navtest_full_common` v1: pet_min, imposed_agent_deceleration, recovery_margin) **plus**
one appended facet, `road_departure`, examined by `road_departure_depth` on every scene (family `any_scene`).

Why: in experiment 1 (single rater, sessions 1-2) every v1 safety facet turned out to be agent-interaction only; plans
that drove into a median or off the road scored high on IE, while PDMS's binary DAC also flagged 1-8 cm kerb clips that
the rater judged safe.

User decisions (2026-11-02):
- metric = max(0, -signed footprint distance to the drivable-area boundary - 0.1 m); inside = 0; tolerance 0.1 m.
  The tolerance was chosen after seeing sessions 1-2 and is frozen before session 3 (pre-registration amendment v5).
- appended to the frozen v1 exam without LLM re-composition; the other facets and metrics are unchanged.
- lineage: the metric's lineage root is `drivable_area_compliance`, which the training cards of `diffusiondrive_v2`
  and `recogdrive_rl` list as an explicit metric (card-literal hard rule of the lineage analyzer). For those two
  planners the facet is **not comparable** and there is no same-facet substitute; their v3 score is reported on the
  three v1 facets and flagged.

Files: `goals.yaml`, `banks/safety.yaml`, `scenarios.yaml` = the v1 files plus the additions above (v1 entries
byte-identical); `banks/comfort.yaml` = v1 copy. Evidence: `<store>_v3/` (v1 evidence + `road_departure_depth`,
v1 tags + `any_scene`). Calibration: `stage5_calibration/reference/navtest_full_logsplit_v2_cal_v1_road.json`.
Frozen exam: `goal_exam/frozen_exams/navtest_full_common/v3.json`.
