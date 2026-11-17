# RUN: Goodhart dose-response (metric overfitting, safety)

Living run log. **Read this first after any disconnect / auto-stop.**

## Goal
Paper reframed (user, 2026-10-25): main thesis = metric overfitting -- a metric used as training target cannot also be
the (sole, unbiased) test evaluation; safety first; OOD dropped for now. Evidence so far (read-only analysis,
scratchpad `overfit/contam_vs_clean.py`): DD -> DDv2 (same init + RL on PDMS): PDMS +3.33, contaminated metrics +1.24,
clean safety -0.95 (ego_evasive_severity -3.30, recovery_margin -2.55); DDv2 is the only planner whose contaminated
and clean deltas vs DD have opposite signs.
This run: dose-response. Over DD's 20 candidates, pick the best of the classifier's top-k by the OFFICIAL score
(oracle), k in {1,2,3,5,10,20}; targets `pdms` and `safe` (NC x DAC x TTC). k = 1 == DD exactly (verified).

## Pipeline
| # | Step | Done marker | Status |
|---|---|---|---|
| 1 | dump DD candidates (GPU, 6069 eval scenes) | `goal_exam_full_goodhart/candidates/diffusiondrive.npz` | ⏳ started 2026-10-25 06:15 |
| 2 | official score of every candidate (7 workers, ~30 min) | `candidates/diffusiondrive_scored.npz` | |
| 3 | select dose sources (11) | `selection_summary.json` | |
| 4 | perturbation (dose sources) | `logs/perturbation.done` | |
| 5 | evidence | `logs/evidence.done` | |
| 6 | analysis (dose curves: PDMS / contaminated / clean safety) | `analysis/dose_response.{md,json,png}` | ✅ 2026-10-25 21:3x |
| 7 | ReCogDrive IL/RL pair (user choice 2026-10-25) via `recogdrive_run.sh` | `recogdrive/report.done` | ⏳ general_eval started 06:29 |

## Resume
```bash
cd /home/ubuntu/evaluation; pgrep -fa goodhart; tail -3 results/goal_exam_full/goodhart_run.log
nohup setsid bash results/goal_exam_full/goodhart_run.sh >> results/goal_exam_full/goodhart_run.log 2>&1 < /dev/null &
```
Smoke test (40 scenes) passed: dump plans == main-run DD plans (diff 0); dd_k1 PDMS == general_eval (diff 0).

## Second planner research (2026-10-25)
Hydra-MDP: public checkpoint only as NAVSIM-v2 camera-only variant inside NVlabs/GTRS (EPDMS, needs porting) -> poor fit.
Better: ReCogDrive 2B IL vs RL (same init, RL = PDMS reward; only released controlled pair; VLM), WoTE (v1, C+L,
PDM-score head), iPad (v1, cameras, scorer trained on PDMS).

## ReCogDrive integration (2026-10-25)
- Code: vendored `planners/third_party/recogdrive` (upstream @5831ee8, only change: `from __future__ import annotations`
  in recogdrive_dit.py for py3.9), adapter `planners/recogdrive_planner.py`, cards `goal_exam/planner_cards/recogdrive_{il,rl}.yaml`,
  registry entries in `configs/planners.yaml`. Weights + SHA256SUMS: `~/navsim_workspace/checkpoints/recogdrive/`.
- Env: conda `recogdrive` = clone of `navsim` + transformers 4.37.2, tokenizers 0.15.1, sentencepiece, einops, decord, accelerate<1.
- Debug split smoke: IL 80 scenes PDMS 0.898, all action-head tensors loaded. ~1 s/scene.
- Plan cache (sqlite, keyed by front-camera pixels + ego statuses): extraction reuses general_eval's plans.
  Fresh GPU passes differ by ~1e-8 PDMS (bf16 VLM noise); cache reads are exact.
- Driver `results/goal_exam_full/recogdrive_run.sh`: general_eval -> extraction -> perturbation -> evidence (all sources)
  -> add-planner (late, 5 lineage runs each) -> report (6-planner report kept as `<report>__6planners`).
- Resume: `nohup setsid bash results/goal_exam_full/recogdrive_run.sh >> results/goal_exam_full/recogdrive_run.log 2>&1 < /dev/null &`

## Log
- 2026-10-25 06:15 UTC — started goodhart_run.sh (nohup setsid).
- 2026-10-25 06:29 UTC — recogdrive_run.sh started (general_eval IL + RL in parallel on the GPU).
- 2026-10-25 20:5x UTC — machine auto-stopped 07:43 UTC (goodhart: steps 1-4 done, evidence interrupted; recogdrive: general_eval ~2473/6069 cached per model). Both drivers resumed.
- 2026-10-25 21:28 UTC — goodhart ALL DONE; analysis run (scripts/analyze_goodhart.py).
  Result: PDMS arm k=20: PDMS +8.67 [7.58,9.95], contaminated -2.52 [-3.27,-1.70], clean safety -2.02 [-2.50,-1.53]
  (monotone in k; safety turns significant at k=5). Driven by ego_progress (+11.78); recovery_margin -8.82,
  ego_evasive_severity -3.01, ttc_min -5.19 while PDMS TTC sub-score +3.86. Safe arm k=20: PDMS +4.99,
  contaminated +1.01, clean +0.53 (all CIs > 0). ReCogDrive still in general_eval.
- 2026-10-25 22:1x UTC — qualitative figures: scripts/viz_goodhart_cases.py -> goal_exam_full_goodhart/analysis/cases/
  {overview,dose_scene,cases}.png + cases.json (deterministic case rule incl. jitter-robust + in-lane lead filter).
  Finding: recovery_margin's corridor follows the instantaneous heading; DD waypoint jitter makes it catch adjacent-lane
  cars (top-drop cases were mostly such). With the 1 s travel direction: #margin<0 985 -> 1577 (official 949 -> 1623),
  mean delta -1.43 m (official -1.93) -> ~3/4 of the effect survives. Check script: scratchpad overfit/rm_heading_check.py.
  Page: https://claude.ai/artifact/2qAzH16RTC88yNzDeCrXzW
- 2026-10-26 01:5x UTC — machine auto-stopped 2026-10-25 23:55 (recogdrive general_eval at 9122/12146 cached per model); driver resumed.
- 2026-10-26 03:18 UTC — recogdrive general_eval DONE (12146 scenes each, sanity passed). PDMS: IL 0.8636, RL 0.9046.
  RL-IL (x100, log bootstrap 95% CI): PDMS +4.10 [3.34,4.90]; EP +5.42 [4.60,6.41]; DAC +3.04 [2.34,3.79];
  TTC +0.46 [-0.17,1.04]; NC -0.09 [-0.38,0.21]; comfort +0.04. Extraction started 03:18.
- 2026-10-26 04:0x UTC — machine auto-stopped ~03:23 during extraction (~2260/12146, partial checkpoints kept); driver resumed.
- 2026-10-26 04:03 UTC — driver now runs in tmux session `recogdrive` (user request). Resume after reboot:
  `cd /home/ubuntu/evaluation && tmux new-session -d -s recogdrive "bash results/goal_exam_full/recogdrive_run.sh 2>&1 | tee -a results/goal_exam_full/recogdrive_run.log; exec bash"`
  Attach: `tmux attach -t recogdrive`. Extraction resumed from 2250/12146 checkpoints.
- 2026-10-26 06:00 UTC — recogdrive evidence DONE (85 min). Raw RL-IL (12146 scenes, log bootstrap 95% CI):
  recovery_margin -0.75 m [-1.01,-0.53]; ego_evasive_severity +0.235 [+0.19,+0.28] (worse); imposed_agent_decel +0.126
  [+0.10,+0.16] (worse); pet_min -0.023 [-0.046,-0.001]; ttc_min -0.034 [-0.048,-0.020]; min_clearance -0.010 (ns);
  proximity_risk_exposure -0.006 [-0.008,-0.004] (better); perturbation_failure -0.053 (better, contaminated).
  #recovery_margin<0: IL 1880, RL 1902. 4 s distance +0.5 m, end speed +0.07 m/s. add-planner IL done (all comparable).
- 2026-10-26 06:08 UTC — recogdrive ALL DONE. Frozen exam report (reports/frozen__navtest_full_common__v1__navtest_full_logsplit_v2,
  6-planner version kept as `__6planners`): all exam metrics comparable for both, no substitutes.
  Safety score: IL 56.7 -> RL 55.9 (pair separable, log bootstrap); interaction_burden 50.7 -> 49.7, recoverability 60.6 -> 59.6.
  Comfort score: IL 44.1 -> RL 28.0 (separable); lon smoothness 52.7 -> 12.7, while PDMS comfort sub-score 99.96 -> 100.0.
  Ranking reversal: PDMS top-2 = DDv2 (0.912), RecogDrive-RL (0.905) = the two PDMS-RL planners; they are the two lowest
  learned planners on safety (55.8, 55.9) and the two lowest of all planners on comfort (31.3, 28.0).
- 2026-10-26 06:5x UTC — BUG FOUND: goodhart_bestofn.py stored candidate sim_states as float32 -> global y (~4.4e6 m)
  quantized up to 0.25 m (x 0.03 m). Comfort evidence unaffected (velocity/accel columns, |d|<1e-7); safety evidence
  noisy (dd_k1 vs main diffusiondrive: recovery_margin mean 15.74 vs 15.94; differs on 4708 scenes). Found by the
  consistency assert in scripts/independent_examiner_vs_pdms.py. Fixed (float64); old outputs moved to
  goal_exam_full_goodhart/_float32_backup_20261026/. Re-running score -> select -> evidence (perturbation unaffected:
  uses raw_poses only). ALL Goodhart safety numbers/figures reported before this line are superseded.
- 2026-10-26 19:01 UTC — machine auto-stopped ~06:33 during the float64 re-run (score at 1400/6069, no per-scene checkpoint).
  Driver restarted in tmux session `goodhart` (`tmux attach -t goodhart`); score restarts from scratch (~25 min), then select -> evidence.
- 2026-10-26 19:54 UTC — float64 re-run ALL DONE (score -> select -> evidence). Re-ran analyze_goodhart.py,
  independent_examiner_vs_pdms.py (consistency asserts passed), viz_goodhart_cases.py. Numbers within 0.1 of the
  superseded float32 run: PDMS arm k=20 PDMS +8.67, clean safety -2.06 [-2.53,-1.57], IE safety -2.67, IE comfort -9.86;
  safe arm k=20 PDMS +4.99, clean +0.54, IE safety +0.51. #recovery_margin<0: 909 -> 1578 (pdms) / 808 (safe).
  Summary: results/goal_exam_full_goodhart/analysis/summary_report.md. Heading-jitter check NOT redone (script lost).
- 2026-10-26 22:4x UTC — IE validity work (user: experiments must centre on the independent exam proving driving ability).
  Mutation test (scripts/ie_mutation_test.py + ie_mutation_analysis.py, driver results/goal_exam_full/mutation_run.sh, tmux
  `mutation`, ~45 min): human plan + push/surge/weave/nobrake defects -> results/goal_exam_full_mutation/. identity == stored human.
  Param sensitivity (scripts/ie_param_sensitivity.py): 12/12 settings keep the verdict; travel-heading k20 effect -1.75 m (89%).
  Report cards: scripts/viz_ie_report_cards.py (goodhart + mutation). Triptychs/GIFs: scripts/viz_goodhart_qualitative.py.
  Write-up: results/independent_examiner/validity_report.md.
- 2026-10-26 23:xx UTC — V6 blind rating page live: https://claude.ai/artifact/VCfRJ9fzFxRRJQeo6aoJBx (db rules: ratings owner-only,
  ratings/{self} interact). Export scripts/blind_rating_export.py (site in scratchpad blind_rating/, key.json private),
  pre-registered analysis scripts/blind_rating_analysis.py <export_dir> (export via ArtifactData list out_dir).
