# IE v4 configuration (2026-11-12)

IE v4 = IE v3 (safety with `road_departure`, comfort; unchanged) **plus** the goal `efficiency`, and the composite
layer **Driving Competence** above the goals.

Why (user decision 2026-11-12): the score the planners were trained on, PDMS, is a composite of safety (NC, DAC, TTC),
comfort (C) and progress (EP). Comparing a composite training score against a single IE goal is not a like-for-like
comparison. IE therefore examines every capability PDMS claims to cover, each with independent evidence, and composes
them without PDMS's aggregation.

## Goal `efficiency`

Facets and metrics (`banks/efficiency.yaml`, code `stage4_evidence/metrics/efficiency/`):

| facet | metric | measures | direction |
|---|---|---|---|
| speed_utilisation | `speedup_utilisation` (bank v3) | starting below the reference speed with a clear path: share of the feasible extra distance (1.5 m/s² towards the reference) gained over keeping the initial speed | higher |
| speed_utilisation | `flow_utilisation` | min(v / same-direction traffic speed, 1) while the path is clear | higher |
| hesitation | `hesitation_time` | seconds below 2 m/s while the path is clear | lower |
| hesitation | `unnecessary_decel` | speed shed while clear and below the reference speed (limit, else traffic flow), on a lane, not turning; undefined without a reference (bank v2) | lower |
| following_gap | `headway_excess` | time headway to a moving lead beyond 3 s (one-sided) | lower |
| following_gap | `lead_speed_deficit` | relative speed deficit to the lead while the gap is already ample | lower |

Independence: every metric is conditioned on the scene's opportunity (clear corridor, posted limit, traffic flow, a
moving lead) and uses **no reference trajectory** -- not the logged human trajectory (the imitation target of IL
planners) and not PDM-Closed (the reference of PDMS's EP). Lineage roots are new (none is `ego_progress`). Caps at 1
and the one-sided headway penalty mean that speeding or tailgating never earn efficiency credit.

Families (`scenarios.yaml`, tagged from the logged scene only): `free_road` (no moving lead, no red connector ahead),
`following` (= safety/following), `launch` (start from rest).

## Driving Competence

`stage8_scoring/competence.py` (user decisions 2026-11-12).

Bank history: v1 counted any deceleration on a clear road, so settling back after overshooting scored as inefficient
(DDv2's surge-and-brake); v2 (user decision 2026-11-12) needs a reference speed. v3 (user decision 2026-11-12):
`speedup_utilisation` replaces `limit_utilisation`. Diagnosis: across the 8 planners only ~5% of the variance of
`limit_utilisation` was due to the planner (the rest is the scene, mainly the shared initial speed of a 4 s horizon),
so the efficiency goal could not even separate constant velocity from DiffusionDrive (bank v2: -1.45 [-3.17, +0.36]).
`speedup_utilisation` subtracts the initial speed (planner share ~26% on the calibration side; slowing a plan to 0.8 v
lowers it in 98% of scenes; robust for 1.0 / 1.5 / 2.0 m/s²). Exams `effpair__<a>__<b>` v1 (calibration `..._eff`) and
v2 (`..._eff2`) and their evidence (`<store>/evidence_eff_v1`, `evidence_eff_v2`) are kept for the record; v3
(calibration `navtest_full_logsplit_v2_cal_v1_road_eff3`) is used. The diagnosis used the bank v2 results (all scenes); the v3 prototype and its parameter check used
calibration-side scenes only.

**Pairing.** In a pairwise comparison every scene uses only the metrics (`paired_items`) and goals
(`paired_goal_scores`) with evidence for BOTH plans: whether e.g. a clear-road metric is defined can depend on the
plan's own trajectory, and scoring A and B on different metric sets biased the comparison.

**Primary: PDMS form.** PDMS = NC x DAC x (5 EP + 5 TTC + 2 C) / 12 is mirrored term for term with IE evidence:
per scene `gate x (5 S_efficiency + 5 S_safety + 2 S_comfort) / 12`, then the mean over scenes. `gate` = 0 if IE's own
at_fault_collision = 1 (NC analogue, IE v7); no DAC analogue (user decision: collision only). A goal without evidence
on a scene is left out and the weights renormalised. Same aggregation as the training score, independent
measurements: a ranking change against PDMS comes from the measurements, not from the aggregation.

**Robustness: does the verdict depend on 5 / 5 / 2?** Per planner pair, joint log-bootstrap draws of the goal
differences:
- verdict: A better / B better (dominance: no goal worse at 95%, at least one better), equal, or **trade-off**;
- weight-robust: share of goal weightings w ~ Dirichlet(1,1,1) under which A is better, and P(A better) over weights
  x bootstrap;
- ranking: Copeland on verdicts, tie-break mean P(better).

Files: `goals.yaml`, `scenarios.yaml` = v3 + efficiency (v3 entries unchanged); `banks/safety.yaml`, `banks/comfort.yaml`
= v3 copies; `banks/efficiency.yaml` new. Evidence: `<store>_v4/` (v3 evidence + efficiency columns, v3 tags +
efficiency families), built by `stage4_evidence/add_efficiency.py`.
