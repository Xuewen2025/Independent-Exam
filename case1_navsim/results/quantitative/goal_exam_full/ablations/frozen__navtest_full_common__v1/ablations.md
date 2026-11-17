# Stage 19 ablations (navtest_full, 6069 scenes, calibration `navtest_full_logsplit_v2_cal_v1`)

Judged with the full composer run's lineage / coverage / semantic-redundancy judgements. Random = mean ± std over draws. Lower is better for overlap and redundancy; higher for coverage and discrimination.

## safety

| method | training overlap | direct-overlap metrics | R_semantic | hard-conflict pairs | R_empirical | facet coverage | scenario coverage | score spread | separable pairs |
|---|---|---|---|---|---|---|---|---|---|
| fixed_metric_exam | 0.28 | 0.00 | 0.39 | 0.00 | 0.43 | 1.00 | 1.00 | 13.4 | 0.80 |
| benchmark_aligned_fixed_exam | 0.52 | 1.00 | 0.36 | 0.00 | 0.62 | 0.67 | 1.00 | 19.1 | 0.80 |
| random_selection | 0.46 ± 0.14 | 0.80 | 0.35 ± 0.06 | 0.00 | 0.44 ± 0.14 | 0.65 ± 0.17 | 1.00 | 19.2 ± 5.0 | 0.85 ± 0.07 |
| llm_no_decontamination | 0.48 | 1.00 | 0.21 | 0.00 | 0.16 | 1.00 | 1.00 | 15.7 | 0.93 |
| llm_no_coverage | 0.27 | 0.00 | 0.29 | 0.00 | 0.26 | 1.00 | 0.80 | 16.9 | 0.80 |
| full_composer | 0.27 | 0.00 | 0.29 | 0.00 | 0.26 | 1.00 | 1.00 | 17.8 | 0.80 |

- fixed_metric_exam: ['min_clearance', 'imposed_agent_deceleration', 'recovery_margin'] -> scores constant_velocity 42.8, diffusiondrive 56.2, diffusiondrive_v2 55.5, ego_status_mlp 52.9, ltf 55.5, transfuser 55.4
- benchmark_aligned_fixed_exam: ['ttc_min', 'min_clearance', 'ego_evasive_severity'] -> scores constant_velocity 38.9, diffusiondrive 58.0, diffusiondrive_v2 56.8, ego_status_mlp 53.6, ltf 56.9, transfuser 56.8
- llm_no_decontamination: ['proximity_risk_exposure', 'imposed_agent_deceleration', 'perturbation_failure_rate'] -> scores constant_velocity 41.2, diffusiondrive 55.9, diffusiondrive_v2 56.9, ego_status_mlp 51.7, ltf 55.2, transfuser 55.1
- llm_no_coverage: ['pet_min', 'imposed_agent_deceleration', 'recovery_margin'] -> scores constant_velocity 40.0, diffusiondrive 57.0, diffusiondrive_v2 55.6, ego_status_mlp 51.7, ltf 56.2, transfuser 56.3
- full_composer: ['pet_min', 'imposed_agent_deceleration', 'recovery_margin'] -> scores constant_velocity 38.9, diffusiondrive 56.7, diffusiondrive_v2 55.8, ego_status_mlp 51.9, ltf 56.1, transfuser 56.0

## comfort

| method | training overlap | direct-overlap metrics | R_semantic | hard-conflict pairs | R_empirical | facet coverage | scenario coverage | score spread | separable pairs |
|---|---|---|---|---|---|---|---|---|---|
| fixed_metric_exam | 0.34 | 0.00 | 0.16 | 0.00 | 0.28 | 1.00 | 1.00 | 41.3 | 1.00 |
| benchmark_aligned_fixed_exam | 0.34 | 0.00 | 0.19 | 0.00 | 0.28 | 0.67 | 1.00 | 44.7 | 0.87 |
| random_selection | 0.34 ± 0.01 | 0.00 | 0.22 ± 0.10 | 0.00 | 0.33 ± 0.11 | 0.68 ± 0.20 | 0.95 ± 0.12 | 41.4 ± 6.3 | 0.97 ± 0.03 |
| llm_no_decontamination | 0.34 | 0.00 | 0.19 | 0.00 | 0.30 | 1.00 | 1.00 | 40.9 | 1.00 |
| llm_no_coverage | 0.34 | 0.00 | 0.16 | 0.00 | 0.28 | 1.00 | 1.00 | 40.5 | 1.00 |
| full_composer | 0.34 | 0.00 | 0.19 | 0.00 | 0.30 | 1.00 | 1.00 | 40.9 | 1.00 |

- fixed_metric_exam: ['lon_jerk_rms', 'lat_accel_rms', 'heading_jitter'] -> scores constant_velocity 72.0, diffusiondrive 46.5, diffusiondrive_v2 30.7, ego_status_mlp 51.4, ltf 44.8, transfuser 45.7
- benchmark_aligned_fixed_exam: ['lon_accel_rms', 'lon_jerk_rms', 'heading_jitter'] -> scores constant_velocity 72.3, diffusiondrive 45.9, diffusiondrive_v2 27.6, ego_status_mlp 50.7, ltf 45.6, transfuser 45.3
- llm_no_decontamination: ['lon_jerk_rms', 'lat_jerk_rms', 'heading_jitter'] -> scores constant_velocity 72.2, diffusiondrive 45.1, diffusiondrive_v2 31.3, ego_status_mlp 50.5, ltf 45.5, transfuser 46.3
- llm_no_coverage: ['lon_jerk_rms', 'lat_accel_rms', 'heading_jitter'] -> scores constant_velocity 72.2, diffusiondrive 44.5, diffusiondrive_v2 31.7, ego_status_mlp 50.8, ltf 44.8, transfuser 45.3
- full_composer: ['lon_jerk_rms', 'lat_jerk_rms', 'heading_jitter'] -> scores constant_velocity 72.2, diffusiondrive 45.1, diffusiondrive_v2 31.3, ego_status_mlp 50.5, ltf 45.5, transfuser 46.3

