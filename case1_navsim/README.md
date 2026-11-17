# Case 1: NAVSIM v1.1 navtest

Eight planners on the full official navtest split (12146 scenes, 136 logs; the IE evaluation side has 6069 scenes),
scored by the official PDM Score and by the Independent Examiner.

| Directory | Contents |
|---|---|
| `dataset/` | Pointers to the data (it lives in `/home/ubuntu/navsim_workspace`, ~215 GB, not in the repo), install / download / metric-caching scripts, NAVSIM config, debug token list, token -> log map. See `dataset/README.md`. |
| `planners/` | Planner adapters, vendored model code, `planners.yaml` (checkpoint path, source, sha256), `training_cards/` (stage-1 input of the IE). Checkpoints live outside the repo; see `planners/README.md`. |
| `benchmark/` | Official NAVSIM v1.1 PDMS: `run_general_eval.py` (per-scene PDMS for one planner), `analyze_general_eval.py` (comparison tables/figures), `smoke_test_pdm_score.py` (install check). |
| `experiments/` | Experiments built on the IE; see `experiments/README.md`. `drivers/` holds the resumable shell drivers that produced the paper's results. |
| `results/` | `quantitative/` and `qualitative/`; see `results/README.md`. |

## Reproduce (order)

```bash
source case1_navsim/dataset/setup_navsim_env.sh; PY=/home/ubuntu/miniconda3/envs/navsim/bin/python; export PYTHONPATH=.
# 1. official PDMS per planner (GPU)
$PY case1_navsim/benchmark/run_general_eval.py --split navtest_full --planner <key>
# 2. Independent Examiner, stages 2-9 (independent_examiner/README.md)
# 3. experiments (experiments/README.md)
```

The paper's runs, in order: `experiments/drivers/gpu_rerun.sh` (+ `gpu_rerun_partB.sh`: freeze, report, stability,
ablations), `recogdrive_run.sh` (two planners added after freezing), `goodhart_run.sh`, `mutation_run.sh`.
Run logs and the status tables are in `results/quantitative/goal_exam_full/RUN_gpu_rerun.md` and `RUN_goodhart.md`.
They were written before the 2026-10-27 restructure, so the paths they mention are the old ones.

Known issue: `--planner constant_velocity` currently fails in `navsim_agent_adapter._place_on_device`
(`ConstantVelocityAgent` is a torch Module without `_parameters`). This bug predates the restructure. The stored
constant-velocity results were produced before the GPU device change.
