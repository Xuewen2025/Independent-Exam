# Dataset (not in the repo)

All data lives in `/home/ubuntu/navsim_workspace/` (the layout the NAVSIM devkit recommends). Nothing here is copied
into the repo. `setup_navsim_env.sh` exports the paths; `navsim_v1_1.yaml` records the pinned devkit and every split.

| Path | Size | What | How it was obtained |
|---|---|---|---|
| `navsim_workspace/navsim/` | 48 MB | NAVSIM devkit, tag `v1.1` (commit `0811876c274e8b058ab2be9b3dcd4d37bd23f177`) | `install_navsim.sh` |
| `navsim_workspace/dataset/maps/` | 1.4 GB | nuPlan maps v1.1 | `download_navsim_smoke_data.sh` |
| `navsim_workspace/dataset/navsim_logs/test/` | 1.0 GB | OpenScene `test` log metadata (136 navtest logs) | `download_navsim_smoke_data.sh` |
| `navsim_workspace/dataset/sensor_blobs/test/` | 209 GB | camera + LiDAR for the full navtest split | `download_navtest_full_sensors.sh` (checked by `check_navtest_full_sensors.py` -> `coverage_check.json`) |
| `navsim_workspace/exp/metric_cache_navtest_full/` | 3.1 GB | official PDM metric cache, full navtest (used by PDMS and by IE stage 2) | `run_metric_caching_navtest_full.sh` |
| `navsim_workspace/exp/metric_cache_smoke_test/` | 24 MB | metric cache for one log (install smoke test) | `run_metric_caching_smoke.sh` |
| `navsim_workspace/exp/metric_cache_general_eval/`, `metric_cache_3planner/` | 227 MB | metric caches of the early 630-scene / 25-scene subsets (results removed 2026-10-27) | — |

Files kept here:

| File | Purpose |
|---|---|
| `navsim_v1_1.yaml` | devkit pin, env vars, split definitions (`debug`, `navtest`, `navtest_full`) |
| `navtest_debug_tokens.txt` | fixed 80-scene debug subset (`--split debug`, software checks only); made by `select_navtest_debug_tokens.py` |
| `navtest_token_log_map.json` | scene token -> log name for the full navtest; input of the IE log split (stage 5) |
| `navtest_member_patterns.txt` | sensor-archive members needed for navtest (used by the download script) |
| `coverage_check.json` | result of the sensor coverage check |

Splits used by the IE: `independent_examiner/stage5_calibration/scene_splits/navtest_full_logsplit_v2.yaml`
(calibration and evaluation logs, frozen).

From scratch:

```bash
bash case1_navsim/dataset/install_navsim.sh
bash case1_navsim/dataset/download_navsim_smoke_data.sh
bash case1_navsim/dataset/download_navtest_full_sensors.sh
bash case1_navsim/dataset/run_metric_caching_navtest_full.sh
```
