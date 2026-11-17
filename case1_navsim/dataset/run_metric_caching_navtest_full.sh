#!/usr/bin/env bash
# case1_navsim/dataset/run_metric_caching_navtest_full.sh
#
# Official metric cache for the FULL navtest split (136 logs, 12146 scenes),
# using the unmodified official run_metric_caching.py and navtest scene
# filter. Needs no sensor data (can run while sensors download).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_navsim_env.sh"
PYTHON=/home/ubuntu/miniconda3/envs/navsim/bin/python
CACHE_PATH="$NAVSIM_EXP_ROOT/metric_cache_navtest_full"
cd "$NAVSIM_DEVKIT_ROOT"
"$PYTHON" navsim/planning/script/run_metric_caching.py \
    train_test_split=navtest \
    worker=ray_distributed_no_torch \
    cache.cache_path="$CACHE_PATH"
echo "Metric cache written to: $CACHE_PATH ($(find "$CACHE_PATH" -name metric_cache.pkl | wc -l) scenes)"
