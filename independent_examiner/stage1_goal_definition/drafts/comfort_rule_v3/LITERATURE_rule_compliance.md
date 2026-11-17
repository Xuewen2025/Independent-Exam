# Literature grounding: rule_compliance facets (IE v2)

Verified on 2026-10-28 from full text, official docs or source code. The two Maierhofer papers are the exception:
only their abstract and metadata could be checked, because the PDFs were blocked.

| Source | Where | Facet(s) | What it says |
|---|---|---|---|
| Caesar et al., nuPlan, arXiv 2106.11810 | §4.3 Metrics | lane/road (off-road) | "Traffic rule violation is used to measure compliance with common traffic rules". It has no traffic-light or speed-limit term. |
| nuPlan devkit, `docs/metrics_description.md` and closed-loop aggregator config | common metrics, challenges 2 and 3 | speed; lane/road | Rule metrics: drivable_area_compliance, driving_direction_compliance ("drives into oncoming traffic") and speed_limit_compliance ("ego's speed exceeds the associated speed limit in the map"). No traffic-light metric. |
| Dauner et al., NAVSIM, NeurIPS 2024, arXiv 2406.15349 | §3 Eq. 1; §5 | lane/road (DAC) | PDMS = NC × DAC × avg(EP, TTC, C). It states that the scores "do not regard certain traffic rules (e.g., stop-sign or traffic light compliance)". |
| Cao et al., Pseudo-Simulation (NAVSIM v2), CoRL 2025, arXiv 2506.04218 | §3.1 EPDMS, Table 1; navsim docs/code | signal (TLC); lane/road (DAC, DDC, LK) | Penalty terms are {NC, DAC, DDC, TLC}; LK is a weighted term. Penalties are dropped where the human expert committed the same violation. There is no speed-limit or stop-sign term. |
| Censi et al., Rulebooks, ICRA 2019, arXiv 1902.09355 | Example 2; Example 11 | speed; lane keeping | "Example 2 (Speed limit)"; "Rule λ - Lane Keeping". |
| Maierhofer et al., interstate rules in temporal logic, IV 2020 | abstract; a citing paper | speed | R_G3 "must not exceed the speed limit" (verified only through a citing paper). |
| Maierhofer et al., intersection rules in temporal logic, IV 2022 | abstract | signal, signs, right-of-way | Covers "signalized, traffic-sign-regulated, and unregulated intersections". |
| CARLA Leaderboard v1.0 / v2.1, official pages and code | Infractions | signal (red light, stop sign); lane/road (off-road, wrong lane, route deviation) | Has no over-speed infraction, only minimum speed. |
| Jia et al., Bench2Drive, arXiv 2406.03877 | App. F, Table 7 | signal; lane/road | Running red light, off-road, route deviation, no give way. |

## Synthesis

- **Each facet has its own verified grounding.**
  - Signal: NAVSIM v2 TLC, CARLA, Bench2Drive.
  - Speed: nuPlan speed_limit_compliance, Rulebooks.
  - Lane/road: nuPlan DAC and driving direction, NAVSIM DAC/DDC/LK, CARLA, Rulebooks.
- **The three-way grouping is our own synthesis.** No single source uses it, and no single benchmark covers all three facets:
  - nuPlan has no signal metric;
  - NAVSIM v2 has no speed metric;
  - CARLA has no over-speed infraction.
- **Categories outside the three facets:**
  - Stop signs, which CARLA scores separately.
  - Right-of-way / yielding.
  - Lane-change and overtaking rules.

  Yielding and safe distance overlap with the safety goal, which is interaction with other road users.
