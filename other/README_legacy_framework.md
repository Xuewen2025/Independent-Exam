# Planner Behavioral Profiling Framework

Code skeleton for the framework described in [`idea.tex`](idea.tex):

```
Planner Profile = General Evaluation + Strength Examination + Weakness Examination
```

Given a planner `pi`, the framework produces a behavioral profile
`P(pi) = [S_general, g, S_g, W_weakness]` instead of a single scalar
score (see `idea.tex`, "Planner Behavioral Profile").

## Status

Most of the framework is still an **interface-first skeleton**: every
module defines the classes/functions implied by `idea.tex` (with
docstrings tying each one back to the corresponding equation/section),
but the research logic itself — probe fitting, redundancy estimation,
scenario search, failure scoring, report rendering, etc. — is left as
`raise NotImplementedError(...)` with a `TODO` describing what needs to
be filled in. The exceptions are small, purely structural pieces
(`GoalRegistry`, `MetricBank`, `FailureClassifier` config loading) that
already parse the YAML configs, since they contain no research logic.

**`general_eval/` and `planners/` are the exception: they are real,
working implementations**, not stubs. `general_eval/` reproduces the
official NAVSIM v1.1 PDM Score end to end (see "NAVSIM v1.1 General
Evaluation (Stage I)" below) via `general_eval/navsim_pdm_runner.py` +
`general_eval/pdms.py`, backed by a real NAVSIM devkit install at
`/home/ubuntu/navsim_workspace`. `planners/` wraps three official NAVSIM
baselines — `ConstantVelocityAgent`, `EgoStatusMLPAgent`, and
`TransfuserAgent` (the latter two with official pretrained checkpoints)
— as `PlannerInterface` adapters, selectable by name via
`planners/registry.py` (see "Three-planner comparison" below).
`general_eval/epdms.py` remains a stub: EPDMS is a NAVSIM v2 metric and
is out of scope while the devkit is pinned to v1.1.

The rest of the framework (`goal_exam/`, `weakness_exam/`, `profiling/`)
is still **benchmark-agnostic by design** and does not import NAVSIM;
`planners/` is what lets those modules eventually drive real NAVSIM
agents through the generic `PlannerInterface`.

## Directory layout

Mirrors `idea.tex`, "Minimal Software Modules":

```
planner/           Abstract planner interface pi (Observation, Trajectory, Scenario, PlannerInterface)
planners/           Concrete planner adapters (e.g. NAVSIM agents -> PlannerInterface)
general_eval/       Stage I: General Evaluation            -> S_general = S_benchmark(pi)  [REAL, NAVSIM-backed]
goal_exam/          Stage II: Strength Examination          -> S_g(pi)
weakness_exam/      Stage III: Weakness Examination         -> W_weakness(pi)
profiling/          Assembles + renders P(pi)
configs/            Data-driven taxonomies (goals, metrics, failure types) + NAVSIM v1.1 pin + planner registry + debug tokens
scripts/            CLI entry points, one per stage plus a full-pipeline runner
results/            Evaluation outputs (PDM score csvs, smoke-test logs)
```

| Module | Corresponds to |
|---|---|
| `planner/planner_interface.py` | Planner `pi`, `Observation`/`Trajectory`/`Scenario` containers |
| `planners/navsim_agent_adapter.py` | Wraps any NAVSIM `AbstractAgent` as a `PlannerInterface` |
| `planners/navsim_constant_velocity_planner.py` | `PlannerInterface` adapter for NAVSIM's `ConstantVelocityAgent` |
| `planners/navsim_ego_status_mlp_planner.py` | `PlannerInterface` adapter for NAVSIM's `EgoStatusMLPAgent` (checkpointed) |
| `planners/navsim_transfuser_planner.py` | `PlannerInterface` adapter for NAVSIM's `TransfuserAgent` (checkpointed, needs sensors) |
| `planners/registry.py` | Config-driven `planner: <key>` -> `PlannerInterface` resolution (see `configs/planners.yaml`) |
| `general_eval/planner_validation.py` | Cross-planner validation: trajectory validity, shared contract, same tokens |
| `general_eval/benchmark_evaluator.py` | `S_general = S_benchmark(pi)` (Stage I) |
| `general_eval/navsim_pdm_runner.py` | Wraps the official NAVSIM v1.1 scorer (no formula reimplementation) |
| `general_eval/pdms.py` | **Real** PDMS evaluator, backed by `navsim_pdm_runner` |
| `general_eval/records.py` | `GeneralEvalRecord` / `ReproducibilityMetadata` dataclasses |
| `general_eval/general_eval_runner.py` | Orchestrates per-planner records, summary stats, comparison, metadata |
| `general_eval/sanity_checks.py` | Soft (non-aborting) sanity checks over `general_eval`'s output |
| `general_eval/epdms.py` | Stub — EPDMS is a NAVSIM v2 metric, out of scope while pinned to v1.1 |
| `configs/planners.yaml` | Planner registry: `planner: <key>` -> adapter class + checkpoint provenance |
| `configs/navtest_debug_tokens.txt` | Fixed 80-token debug subset (`--split debug`; see "Deterministic debug subset") |
| `scripts/analyze_general_eval.py` | Descriptive-only figures + paired comparison from `per_scene.csv` (no NAVSIM import) |
| `goal_exam/goal_registry.py` | Goal taxonomy `G` (Stage II, "Declared Driving Goal") |
| `goal_exam/metric_bank.py` | Goal-specific evaluation set `E_g = {m_1,...,m_K}` |
| `goal_exam/independence_estimator.py` | `D_k`, `I_k`, and metric-selection objective `M_g*` ("Metric Non-Redundancy") |
| `goal_exam/strength_evaluator.py` | `S_g(pi)` ("Strength Score") |
| `weakness_exam/scenario_generator.py` | Scenario parameter space `theta_s`, generator `s(theta_s)` |
| `weakness_exam/trajectory_perturbation.py` | Trajectory variants for counterfactual search |
| `weakness_exam/blindspot_search.py` | Blind-spot discovery constrained on `S_general` |
| `weakness_exam/counterfactual_search.py` | Blind-spot discovery constrained on `O_train` |
| `weakness_exam/failure_classifier.py` | Failure categories `c`, `W_c(pi)`, `W_weakness(pi)` |
| `profiling/behavioral_profile.py` | `P(pi) = [S_general, g, S_g, W_weakness]` |
| `profiling/report_generator.py` | Human-readable report (see `idea.tex` example output) |

## Setup

No package installation / `pyproject.toml` — this is a plain script
tree. From this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Because there is no installed package, run any script with this
directory on `PYTHONPATH` so the `planner.*`, `general_eval.*`, etc.
imports resolve:

```bash
PYTHONPATH=. python scripts/generate_profile.py --help
```

## NAVSIM v1.1 General Evaluation (Stage I)

`general_eval/` reproduces the **official** NAVSIM PDM Score, pinned to
devkit tag `v1.1` (commit `0811876c274e8b058ab2be9b3dcd4d37bd23f177`).
It does not reimplement the PDMS formula: scoring components are
instantiated at runtime from NAVSIM's own, unmodified
`default_scoring_parameters.yaml`, and scores come from the official
`navsim.evaluate.pdm_score.pdm_score` function.

### Two separate Python environments

This is important and easy to get wrong:

- The plain venv from **Setup** above (any Python 3.10, just
  `numpy`/`scipy`/`scikit-learn`/`PyYAML`) runs everything in
  `goal_exam/`, `weakness_exam/`, `profiling/`, and the generic
  `scripts/*.py` pipeline runners. It does **not** have `navsim`
  installed and cannot import `general_eval/pdms.py` or `planners/`.
- A dedicated **conda env named `navsim`** (Python 3.9, created from the
  devkit's own `environment.yml`) is required for anything that imports
  NAVSIM: `general_eval/navsim_pdm_runner.py`, `general_eval/pdms.py`,
  `planners/*`, and `scripts/smoke_test_pdm_score.py`. Its interpreter
  lives at `/home/ubuntu/miniconda3/envs/navsim/bin/python`.

### Workspace layout

The NAVSIM devkit + dataset live **outside** this project, at
`/home/ubuntu/navsim_workspace/` (per the devkit's own recommended
layout), so that tens-to-hundreds of GB of third-party code/data never
mix with this repo:

```
/home/ubuntu/navsim_workspace/
├── navsim/            devkit checkout, pinned to tag v1.1
├── checkpoints/        official pretrained checkpoints (ego_status_mlp/, transfuser/)
├── exp/                metric caches + evaluation csv outputs
│   ├── metric_cache_smoke_test/   (43 cached navtest scenes, 1 log; Stage I smoke test)
│   ├── metric_cache_3planner/     (25 cached navtest scenes, 1 log; step 2 validation)
│   └── metric_cache_general_eval/ (630 cached navtest scenes, 10 logs; general_eval module)
└── dataset/
    ├── maps/           nuPlan maps (nuplan-maps-v1.1.zip)
    ├── navsim_logs/test/    OpenScene `test`-split log metadata (136 navtest logs included)
    └── sensor_blobs/test/   EMPTY except for 10 logs (see "Three planners" -> "Scene-data provenance")
```

All required env vars are centralized in `scripts/setup_navsim_env.sh`
and mirrored (for documentation + the smoke test's assertions) in
`configs/navsim_v1_1.yaml`.

### Why no 217GB of sensor data

`navtest`'s sensor blobs alone are ~217GB. NAVSIM's `SceneLoader` only
reads sensor files that an agent's `get_sensor_config()` actually
requests. `ConstantVelocityAgent` (the baseline used for this stage)
returns `SensorConfig.build_no_sensors()`, so metric caching and PDM
scoring both run correctly with **zero** sensor data downloaded — only
maps (~970MB) and the `test`-split log metadata (~476MB, logs/tracks
only). Download sensor blobs later (see
`download/download_test.sh` in the devkit) only once a camera/LiDAR
agent needs to be evaluated.

### Commands to reproduce from scratch

```bash
# 1. Install the pinned devkit + conda env (documents every command;
#    see the script for what each step does)
bash evaluation/scripts/install_navsim.sh

# 2. Download maps + test-split log metadata (no sensor blobs)
bash evaluation/scripts/download_navsim_smoke_data.sh

# 3. Export NAVSIM env vars into your current shell
source evaluation/scripts/setup_navsim_env.sh

# 4. Cache official PDM-scoring metadata for one navtest log (~43 scenes,
#    ~1-2 minutes, CPU only)
bash evaluation/scripts/run_metric_caching_smoke.sh

# 5. Run the smoke test: one navtest scene, one agent, official PDM Score
cd evaluation
PYTHONPATH=. /home/ubuntu/miniconda3/envs/navsim/bin/python scripts/smoke_test_pdm_score.py
```

The smoke test asserts NAVSIM==1.1.0 from the pinned checkout, the
official `pdm_score` function (by module + source file path), and the
4s@10Hz (40 poses, 0.1s interval) evaluation horizon, before printing
the full PDM sub-metric breakdown and final score for one scene.

To score the **entire** cached smoke-test log (43 scenes) instead of
just one, use `general_eval.pdms.PDMSEvaluator` directly — it has been
cross-checked to reproduce the official CLI (`run_pdm_score.py`) batch
average exactly (`0.2694...` for `ConstantVelocityAgent` on this log).
To scale up to the full `navtest` split (136 logs / 12146 scenes), drop
the `log_names` override in `run_metric_caching_smoke.sh` and switch
`worker=sequential` to `worker=ray_distributed_no_torch` for
multi-core parallelism — still no sensor blobs required.

**Do not proceed to multi-planner comparison until the smoke test
passes.**

## Three planners

Three baseline planners are registered in `configs/planners.yaml` and
selectable by name through `planners/registry.py`:

| `planner:` key | NAVSIM class | Checkpoint | Sensors needed |
|---|---|---|---|
| `constant_velocity` | `ConstantVelocityAgent` | none (rule-based) | none |
| `ego_status_mlp` | `EgoStatusMLPAgent` | `ego_status_mlp_seed_0.ckpt` | none |
| `transfuser` | `TransfuserAgent` | `transfuser_seed_0.ckpt` | 8 cameras + LiDAR |

All three are driven through **the same evaluation code path**
(`general_eval.general_eval_runner` -> `general_eval.pdms.PDMSEvaluator`),
via adapters that instantiate the official, unmodified NAVSIM agent
classes from their own shipped hydra configs
(`navsim/planning/script/config/common/agent/*.yaml`) — model
architecture and preprocessing are untouched.

### Checkpoint provenance

Both checkpointed planners use **seed 0** from the official
`autonomousvision/navsim_baselines` Hugging Face repo, downloaded as-is
(not retrained). Exact filenames, source URLs, and SHA-256 hashes are
recorded in `configs/planners.yaml`, cross-checked live against the file
on disk on every run (`metadata.json` -> `checkpoint_sha256_matches_registry`),
and reproduced here:

| File | Source | SHA-256 |
|---|---|---|
| `ego_status_mlp_seed_0.ckpt` (6,518,594 bytes) | `huggingface.co/autonomousvision/navsim_baselines/resolve/main/ego_status_mlp/ego_status_mlp_seed_0.ckpt` | `87d75b0f43d077ac3531370d7cccac98656d4e9b5ce5fa6618e28b7358b3a86b` |
| `transfuser_seed_0.ckpt` (672,447,984 bytes) | `huggingface.co/autonomousvision/navsim_baselines/resolve/main/transfuser/transfuser_seed_0.ckpt` | `cfe7e2410a3409b3291e20b6b765e6b1a53cccd7ba5471f17dd0acb00e38faf3` |

Stored at `/home/ubuntu/navsim_workspace/checkpoints/{ego_status_mlp,transfuser}/`.

### Scene-data provenance

`TransfuserAgent` needs real camera+LiDAR data
(`SensorConfig.build_all_sensors`), unlike the other two. Full navtest
sensor data is 217GB across 32 camera + 32 LiDAR shard archives, with no
way to download a single log's sensors in isolation. Rather than pull
all 217GB, shard indices **0, 1, and 2** (~18GB combined) were streamed
through `tar`, extracting only the files for logs confirmed (via the
shards' table of contents) to be among the official 136 navtest logs.
This yielded **10 navtest logs / 630 cached scenes** with full sensor
coverage — the standing scene set used by `scripts/run_general_eval.py`
(see `configs/navsim_v1_1.yaml -> general_eval` for the exact log list
and shard filenames). Step 2's original single-log/25-scene set
(`configs/navsim_v1_1.yaml -> three_planner_comparison`) and the Stage I
smoke-test log remain untouched/available, just no longer used by this
script.

## General Evaluation module

`general_eval/general_eval_runner.py` + `general_eval/records.py` +
`general_eval/sanity_checks.py` implement the **conventional, official
overall evaluation** that must happen, unmodified, before any future
Stage II (strength) or Stage III (weakness) analysis — this module does
not import `goal_exam/` or `weakness_exam/` and never will.

### GeneralEvalRecord

One row per `(planner, scene)`, built directly from the official
`navsim.common.dataclasses.PDMResults` returned by
`navsim.evaluate.pdm_score.pdm_score` (`general_eval/records.py`) —
field values are copied, never recomputed:

```python
GeneralEvalRecord(
    scene_token, planner_name,
    pdms,                       # <- PDMResults.score
    no_collision,                # <- PDMResults.no_at_fault_collisions
    drivable_area_compliance,
    time_to_collision,           # <- PDMResults.time_to_collision_within_bound
    ego_progress, comfort,
    log_name, timestamp,         # read from the raw log metadata, no sensor I/O
)
```

`planner_trajectory` / `executed_or_simulated_trajectory` fields exist
on the dataclass but are deliberately left `None` at this stage (project
decision: CSV rows stay scalar-only — arrays don't serialize cleanly
into a per-scene CSV row; a later stage can populate them via a side
`.npz` without changing this schema).

### Commands

```bash
# 1. Sensor data (10 logs, shards 0-2) + official checkpoints (seed 0)
bash evaluation/scripts/download_navsim_3planner_data.sh   # shard 0 (used by both step2 and general_eval)
# (shards 1-2 extracted the same way; see configs/navsim_v1_1.yaml -> general_eval for the full log list)

# 2. Official metric cache for all 10 logs (navtest filter, 630 scenes)
#    worker=ray_distributed_no_torch for multi-core parallelism
python $NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py \
    train_test_split=navtest worker=ray_distributed_no_torch \
    'train_test_split.scene_filter.log_names=[...]' \
    cache.cache_path=$NAVSIM_EXP_ROOT/metric_cache_general_eval

# 3. Evaluate
source evaluation/scripts/setup_navsim_env.sh
cd evaluation
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python

PYTHONPATH=. $PY scripts/run_general_eval.py --planner constant_velocity
PYTHONPATH=. $PY scripts/run_general_eval.py --planner ego_status_mlp
PYTHONPATH=. $PY scripts/run_general_eval.py --planner transfuser
PYTHONPATH=. $PY scripts/run_general_eval.py --planner all   # + comparison + sanity report
```

Every run (single-planner or `all`) still enforces Step 2's checks
(`general_eval/planner_validation.py`, hard asserts, fail before/just
after scoring): checkpoint loads successfully, a sampled trajectory is a
well-formed NAVSIM `Trajectory`; `--planner all` additionally asserts an
identical trajectory shape/sampling/coordinate-convention contract
across all three planners.

### Outputs

```text
results/general_eval/<planner>/per_scene.csv    # one row per GeneralEvalRecord
results/general_eval/<planner>/summary.json     # stats, see below
results/general_eval/<planner>/metadata.json    # reproducibility metadata
results/general_eval/<planner>/sanity_report.json
results/general_eval/comparison.csv             # one row per planner, same stats
results/general_eval/sanity_report.json         # per-planner + cross-planner
```

`summary.json` contains `number_of_scenes`; `mean/median/std/p10/p25/p75/p90`
of `pdms`; `mean_nc/mean_dac/mean_ttc/mean_ep/mean_comfort`; and four
**failure rates** (`collision_failure_rate`, `dac_failure_rate`,
`ttc_failure_rate`, `comfort_failure_rate`). `ego_progress` deliberately
has **no** failure rate: it is an official continuous ratio in `[0, 1]`
with no official pass/fail threshold, whereas NC/DAC/TTC/Comfort are all
official discrete `{0, (0.5,) 1}` values with `1.0` meaning "fully
compliant" — failure is defined uniformly as `value < 1.0` across all
four (so `collision_failure_rate` counts both an at-fault collision,
`NC=0`, and a not-at-fault collision, `NC=0.5`, as a "collision
occurred").

`metadata.json` records, per experiment: live-read NAVSIM git
commit/tag (`git rev-parse`/`describe` against `$NAVSIM_DEVKIT_ROOT`,
not hardcoded), planner class, checkpoint path + live SHA-256 (+ whether
it matches `configs/planners.yaml`'s recorded hash), evaluation split,
scene-filter log names, number of scenes, random seed (fixed to `0` and
set before each run — the three current planners are deterministic at
inference, this is for forward-compatibility), UTC date, and the exact
command line used.

### Sanity checks (soft: logged, never abort the run)

`general_eval/sanity_checks.py`, run automatically on every invocation
and written to each planner's `sanity_report.json` (+ a top-level one
with the cross-planner check, for `--planner all`):

- no duplicate scene tokens;
- every official component value is finite and within its official
  valid set/range (NC∈{0,0.5,1}, DAC/TTC/Comfort∈{0,1}, EP/PDMS∈[0,1]);
- mean PDMS recomputed from the saved records matches
  `PDMSEvaluator`'s own aggregate, **and** matches re-reading the
  just-written `per_scene.csv` from disk (catches serialization bugs,
  not just logic bugs);
- `record.pdms` is exactly the official `PDMResults.score` for that
  token (guards against any custom metric ever touching PDMS);
- (only for `--planner all`) all planners share exactly the same scene
  token set.

All checks passed on the 630-scene run documented below.

### Observed result (630 navtest scenes, 10 logs)

| planner | N | mean PDMS | median | std | collision_fail | dac_fail | ttc_fail |
|---|---|---|---|---|---|---|---|
| constant_velocity | 630 | 0.1849 | 0.0000 | 0.2819 | 51.6% | 32.5% | 71.3% |
| ego_status_mlp | 630 | 0.7542 | 0.9589 | 0.3710 | 6.8% | 14.3% | 19.0% |
| transfuser | 630 | 0.8897 | 0.9740 | 0.2381 | 0.6% | 4.9% | 6.8% |

With 630 scenes instead of 25, the ranking now matches the official
NAVSIM paper (`transfuser > ego_status_mlp > constant_velocity`) rather
than the small-sample noise seen in the earlier 25-scene check.

## Deterministic debug subset

Before investing in the full, 12146-scene navtest split, `--split debug`
gives a fixed, tiny (80-scene) subset for fast end-to-end pipeline
validation.

### What `--split navtest` means today

Both `--split debug` and `--split navtest` are implemented in
`scripts/run_general_eval.py`, but **`--split navtest` currently maps to
Step 3's `general_eval` scene set (630 scenes / 10 logs)**, not the true
official navtest split (136 logs / 12146 scenes) — that would need the
full 217GB sensor download and a full-split metric-caching run, neither
of which has been done (tracked as `configs/navsim_v1_1.yaml ->
full_navtest_todo`, explicitly marked `not_yet_resourced`). This is a
deliberate scope decision (confirmed before implementing, given the
resource cost), not a naming bug — Step 4's requirement 8 ("only after
assertions pass should the code be considered **ready for** full navtest
evaluation") is itself future tense, i.e. this step is about getting the
pipeline *ready*, not about executing the full run.

### The debug subset

`configs/navtest_debug_tokens.txt`: 80 scene tokens (within the required
50-100), generated once by `scripts/select_navtest_debug_tokens.py` and
committed to the repo (re-running the generator is unnecessary but
reproducible — same seed, same output). Selection method: drawn from
Step 3's already-cached, already-sensor-covered 630-scene set, 8 tokens
sampled per log (seed 0) so the debug set is stratified across all 10
logs rather than clustered in one. Because every debug token is already
inside the `general_eval` metric cache and has real sensor data on disk,
`--split debug` needs **zero** extra downloading or caching — that's the
point: instant validation before any expensive run.

`general_eval/navsim_pdm_runner.load_debug_tokens` / `build_debug_scene_filter`
load this file and build a `SceneFilter` with an explicit `tokens=` list
(reusing navtest's own `num_history_frames`/`num_future_frames`/`has_route`
semantics — only *which* tokens are in scope changes).

### Never a benchmark result

Every debug-split output is kept in a **physically separate** directory,
`results/general_eval_debug/` (vs. `results/general_eval/` for
`--split navtest`), and every `summary.json`/`metadata.json`/
`sanity_report.json` produced under it is stamped with
`"split": "debug"`; `summary.json` additionally carries
`"DO_NOT_REPORT_AS_BENCHMARK": true`. The CLI also prints a `*** DEBUG
SPLIT ***` banner at the start and in the comparison table. This
satisfies requirement 5 ("the debug split ... must never be reported as
the final benchmark result") structurally, not just by convention.

### Commands

```bash
source evaluation/scripts/setup_navsim_env.sh
cd evaluation
PY=/home/ubuntu/miniconda3/envs/navsim/bin/python

# (one-time, already done; committed to the repo)
PYTHONPATH=. $PY scripts/select_navtest_debug_tokens.py

# Test the full pipeline on the debug split, all three planners:
PYTHONPATH=. $PY scripts/run_general_eval.py --planner constant_velocity --split debug
PYTHONPATH=. $PY scripts/run_general_eval.py --planner ego_status_mlp --split debug
PYTHONPATH=. $PY scripts/run_general_eval.py --planner transfuser --split debug
PYTHONPATH=. $PY scripts/run_general_eval.py --planner all --split debug   # comparison table

# Same planner, the "navtest" (630-scene) split:
PYTHONPATH=. $PY scripts/run_general_eval.py --planner ego_status_mlp --split navtest

# Requirement 8's readiness gate (reads the debug-split artifacts above;
# does not re-run anything):
PYTHONPATH=. $PY scripts/check_navtest_readiness.py
```

`check_navtest_readiness.py` re-checks, from the artifacts on disk: the
debug subset is 50-100 tokens with no duplicates, all three planners ran
on *exactly* the committed token set, the cross-planner sanity report
passed, the comparison table exists, and every planner's metadata shows
the correct NAVSIM v1.1 git pin and a checkpoint SHA-256 matching
`configs/planners.yaml`. It writes
`results/general_eval_debug/readiness_gate.json` and exits non-zero if
anything fails (so it can gate a future step with `&&`).

### Observed result (80-scene debug subset)

| planner | N | mean PDMS | median | std | collision_fail |
|---|---|---|---|---|---|
| constant_velocity | 80 | 0.2330 | 0.0000 | 0.3185 | 42.5% |
| ego_status_mlp | 80 | 0.7168 | 0.9322 | 0.3799 | 5.0% |
| transfuser | 80 | 0.8470 | 0.9664 | 0.3107 | 0.0% |

Same ranking as the 630-scene run (as expected, since it's a stratified
subset of the same data); absolute numbers differ slightly, which is
exactly why this split must never be quoted as a benchmark result.
**Readiness gate: PASS (15/15 checks)** —
`results/general_eval_debug/readiness_gate.json`.

## General Evaluation visualization

`scripts/analyze_general_eval.py` is a lightweight, **purely descriptive**
analysis of `general_eval`'s output. It only reads
`results/general_eval/*/per_scene.csv` (or the debug split's, with
`--split debug`) — it does not import `navsim` and does not touch
`goal_exam/`/`weakness_exam/`. Per project instruction, it never labels
a difference a "strength" or "weakness"; that framing belongs to a
future Stage II/III module.

```bash
PYTHONPATH=. /home/ubuntu/miniconda3/envs/navsim/bin/python scripts/analyze_general_eval.py
# or, for the debug split:
PYTHONPATH=. /home/ubuntu/miniconda3/envs/navsim/bin/python scripts/analyze_general_eval.py --split debug
```

### Figures (`results/general_eval/figures/`)

| File | Content |
|---|---|
| `pdms_distribution.png` | Histogram of per-scene PDMS, one small-multiple panel per planner, mean/median marked |
| `pdms_boxplot.png` | Box plot of per-scene PDMS by planner, with jittered individual scenes overlaid |
| `component_means.png` | Grouped bar chart of mean NC / DAC / TTC / EP / Comfort, one bar per planner per component |
| `pairwise_scatter.png` | One scatter plot per planner pair (A's PDMS vs. B's PDMS), identical scene tokens, diagonal reference line, Pearson *r* annotated |

### `paired_comparison.csv`

One row per unordered planner pair, computed on the **inner-joined**
(identical) scene-token set:

```text
planner_a, planner_b, n_common_scenes,
mean_pdms_diff_a_minus_b, median_pdms_diff_a_minus_b,
frac_a_gt_b, frac_a_lt_b, frac_approximately_tied, tie_epsilon,
pearson_r
```

"Approximately tied" uses `tie_epsilon = 1e-3` (PDMS is bounded in
`[0, 1]`; this absorbs floating-point noise without swallowing real
differences) — recorded in the CSV itself so the threshold is never
ambiguous downstream. `pearson_r` is an extra descriptive statistic
(not requested, but free given the paired data) — still purely
descriptive, not an interpretation.

Observed on the 630-scene `general_eval` run:

| planner_a | planner_b | mean diff (a−b) | frac a>b | frac a<b | frac tied | pearson r |
|---|---|---|---|---|---|---|
| constant_velocity | ego_status_mlp | −0.569 | 3.3% | 80.0% | 16.7% | 0.234 |
| constant_velocity | transfuser | −0.705 | 0.5% | 93.7% | 5.9% | 0.149 |
| ego_status_mlp | transfuser | −0.136 | 26.2% | 36.7% | 37.1% | 0.370 |

## Extending the skeleton

- **Add a planner**: subclass `PlannerInterface` in a new adapter module
  and implement `predict`, `declared_goal`, `training_objective`. For a
  NAVSIM agent specifically, subclass `planners.NavsimAgentAdapter`
  instead (see `planners/navsim_constant_velocity_planner.py`).
- **Add a benchmark**: subclass `BenchmarkEvaluator` (see
  `general_eval/pdms.py` for a real, working example backed by NAVSIM).
- **Add a goal**: add an entry to `configs/goals.yaml`.
- **Add a metric**: add an entry under the goal in `configs/metrics.yaml`,
  then implement a `Metric` subclass (see `goal_exam/metric_bank.py`)
  and register it on a `MetricBank` instance.
- **Add a failure category**: add an entry to `configs/failure_types.yaml`
  and a corresponding `FailureCategory` enum value plus loss function.

## Pipeline (idea.tex, "Implementation Pipeline")

```
planner
   |
   v
standard benchmark evaluation        -> scripts/run_general_eval.py
   |
   +------> general score
   |
   v
declared goal + training objective
   |
   v
independent metric selection
   |
   v
strength examination                 -> scripts/run_strength_exam.py
   |
   +------> verified strength profile
   |
   v
blind-spot / stress-test search      -> scripts/run_weakness_exam.py
   |
   +------> weakness profile
   |
   v
final behavioral profile             -> scripts/generate_profile.py
```

## Goal Examiner (Stage II, LLM-guided semantic evidence composition)

"The LLM decides *what* is examined; deterministic metrics decide *how the planner performs*."
Code under `goal_exam/{banks,configs,planner_cards,composer,extraction,metrics,evaluator,reports}`
(the older `goal_exam/{goal_registry,metric_bank,independence_estimator,strength_evaluator}.py`
skeleton is untouched and unused by this pipeline).

| Stage | Where |
|---|---|
| 0 goals + facets | `goal_exam/configs/goals.yaml` |
| 1 evidence banks (closed world for the LLM) | `goal_exam/banks/{safety,comfort}.yaml` |
| 2 training cards (strictly from official code; `unknown` where undocumented) | `goal_exam/planner_cards/*.yaml` |
| 3 lineage decontamination (LLM classifies, code excludes) | `goal_exam/composer/lineage_analyzer.py` |
| 4 redundancy: semantic (LLM, hard rule) + empirical (abs Spearman, soft) | `goal_exam/composer/redundancy_analyzer.py`, `scripts/compute_empirical_redundancy.py` |
| 5 coverage map C(f,m), 6 scenario assignment | `goal_exam/composer/{coverage_analyzer,scenario_assigner}.py` |
| 7-9 common exam + per-planner extension, strict schema | `goal_exam/composer/{exam_composer,schema}.py` |
| 6 scenario families (rule-based tagger -- NAVSIM has no scenario labels) | `goal_exam/configs/scenarios.yaml`, `goal_exam/extraction/scenario_tagger.py` |
| 10 deterministic metrics | `goal_exam/metrics/` (unit tests: `goal_exam/tests/`) |
| 10 recoverability counterfactuals | `goal_exam/metrics/safety/recovery_margin.py`, `scripts/extract_perturbation_inputs.py` |
| 11 frozen, scenario-conditional reference calibration | `goal_exam/evaluator/normalizer.py`, `goal_exam/reference/navtest630_v1.json` |
| 12 goal / facet scores + report | `goal_exam/evaluator/scorer.py`, `goal_exam/reports/profile_builder.py` |
| 13 exam confidence C_facet x C_scenario x C_method | `goal_exam/evaluator/scorer.py` |
| 14 selection stability (repeated compositions) | `scripts/compose_goal_exam.py --repeats N`, `scripts/analyze_selection_stability.py` |
| 19 ablations | `goal_exam/configs/ablations.yaml`, `goal_exam/evaluator/exam_quality.py`, `scripts/run_ablations.py` |

Phase 2 (2026-10-14) design decisions:
- **Recoverability** (no planner re-run): `recovery_margin` (below); `perturbation_failure_rate` = share of 6 deterministic
  waypoint perturbations (lateral drift +-0.5 m, yaw +-2 deg, speed x0.9/x1.1) whose official
  LQR + bicycle re-simulation fails the official at-fault-collision or drivable-area check.
- **Redundancy**: semantic and empirical matrices are kept and reported separately, never
  blended. Semantic (near-)transformations are a hard rule for the common exam; empirical
  |Spearman| is only a soft tie-breaker, audited in code (`empirical_audit`). Priority:
  decontamination > facet coverage > method diversity > empirical non-redundancy.
- **Exam confidence**: C_facet = covered facets / all facets; C_scenario = families used with
  >= min_family_samples defined values / all families; C_method = distinct measurement
  families / #common metrics.
- **Ablation baselines** (Stage 19): primary = expert-designed fixed exam (safety: min_clearance,
  imposed_agent_deceleration, recovery_margin; comfort: lon_jerk_rms, lat_accel_rms,
  heading_jitter); secondary = benchmark-aligned (PDMS-related) fixed exam.
- `recovery_margin` (RSS-style): min over time and corridor agents of gap minus the distance ego
  would need if the agent ahead braked at 6 m/s^2 and ego reacted after 0.75 s at 4 m/s^2.
- ExamSpecification v2 adds `coverage_map` and `redundancy`; v1 specs still validate.

Key conventions: every source keeps both `planner_raw` waypoints and the `pdm_simulated`
execution (official LQR + bicycle model; reproduces general_eval PDMS exactly). Exam metrics use
`pdm_simulated`; `raw__*` comfort values and `exec_*` plan-execution discrepancy are diagnostics.
The reference population is {CV, EgoMLP, TransFuser, human, PDM-Closed}; human and PDM-Closed
only anchor the scale and are never ranked. The calibration is frozen: rebuilding an existing id
is refused, and a changed metric definition invalidates it (hash check).

```bash
source scripts/setup_navsim_env.sh; PY=/home/ubuntu/miniconda3/envs/navsim/bin/python
PYTHONPATH=. $PY scripts/extract_goal_exam_inputs.py --split navtest     # ~8 min, 5 sources x 630 scenes
PYTHONPATH=. $PY scripts/extract_perturbation_inputs.py --split navtest --workers 4   # recoverability re-simulation
PYTHONPATH=. $PY scripts/compute_goal_evidence.py --split navtest        # tags + raw evidence
PYTHONPATH=. $PY scripts/build_reference_calibration.py --calibration-id navtest630_v2   # once; refuses overwrite
PYTHONPATH=. $PY scripts/compute_empirical_redundancy.py --split navtest # Stage 4 empirical part
export OPENROUTER_API_KEY=$(cat ~/.openrouter_key)                       # chmod 600, outside the repo
PYTHONPATH=. $PY scripts/compose_goal_exam.py --goals safety,comfort --model nvidia/nemotron-3-super-120b-a12b:free \
    --empirical-redundancy results/goal_exam/redundancy/empirical__all.json
PYTHONPATH=. $PY scripts/run_goal_exam.py --split navtest --calibration-id navtest630_v2   # -> results/goal_exam/reports/<run>/report.md
# Stage 14 / 19 (framework; run for real with a stronger composer model)
PYTHONPATH=. $PY scripts/compose_goal_exam.py --repeats 5 --empirical-redundancy ... && PYTHONPATH=. $PY scripts/analyze_selection_stability.py --group <group id>
PYTHONPATH=. $PY scripts/compose_goal_exam.py --ablation skip_decontamination --empirical-redundancy ...
PYTHONPATH=. $PY scripts/compose_goal_exam.py --ablation skip_coverage_constraints --empirical-redundancy ...
PYTHONPATH=. $PY scripts/run_ablations.py --split navtest --calibration-id navtest630_v2 --full-run <run> --no-decontam-run <run> --no-coverage-run <run>
PYTHONPATH=. $PY -m pytest goal_exam/tests -q
```
