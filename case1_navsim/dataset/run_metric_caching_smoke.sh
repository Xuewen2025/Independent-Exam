#!/usr/bin/env bash
# case1_navsim/dataset/run_metric_caching_smoke.sh
#
# Runs the OFFICIAL NAVSIM metric-caching script
# ($NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py),
# restricted to ONE navtest log (see case1_navsim/dataset/navsim_v1_1.yaml ->
# smoke_test.log_name), as a fast precondition for
# case1_navsim/benchmark/smoke_test_pdm_score.py.
#
# This only narrows *which* navtest scenes are cached (via
# train_test_split.scene_filter.log_names); it still uses the official,
# unmodified `navtest` scene filter and the official caching
# implementation -- nothing about the metric cache itself is
# reimplemented. Expect ~43 cached scenes for the default log, taking
# roughly 1-2 minutes single-threaded (no GPU, no sensor data needed).
#
# To cache the FULL navtest split (136 logs / 12146 scenes) instead,
# drop the `train_test_split.scene_filter.log_names=[...]` override and
# use `worker=ray_distributed_no_torch` for parallelism across CPU cores.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_navsim_env.sh"

PYTHON=/home/ubuntu/miniconda3/envs/navsim/bin/python
LOG_NAME="2021.06.03.12.02.06_veh-35_01100_01227"
CACHE_PATH="$NAVSIM_EXP_ROOT/metric_cache_smoke_test"

cd "$NAVSIM_DEVKIT_ROOT"
"$PYTHON" navsim/planning/script/run_metric_caching.py \
    train_test_split=navtest \
    "train_test_split.scene_filter.log_names=[\"$LOG_NAME\"]" \
    worker=sequential \
    cache.cache_path="$CACHE_PATH"

echo "Metric cache written to: $CACHE_PATH"
