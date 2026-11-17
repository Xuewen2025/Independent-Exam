#!/usr/bin/env bash
# case1_navsim/dataset/download_navsim_smoke_data.sh
#
# Documents (and, run as-is, reproduces) the data download needed for
# the Stage I smoke test: nuPlan maps + OpenScene `test`-split metadata
# (logs only). It deliberately does NOT download the 217GB test-split
# sensor camera/lidar blobs, because the smoke-test agent
# (ConstantVelocityAgent) declares `SensorConfig.build_no_sensors()` and
# never reads them. Download sensor blobs separately (see
# download/download_test.sh in the devkit) only once a sensor-based
# agent needs to be evaluated.
#
# NOTE: per the OpenScene/nuPlan dataset license, review the license
# file at https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/LICENSE
# before downloading.
set -euo pipefail

DATASET_ROOT=/home/ubuntu/navsim_workspace/dataset

# --- 1. nuPlan maps (~970MB) ------------------------------------------------
cd "$DATASET_ROOT/maps"
wget -q --show-progress https://motional-nuplan.s3-ap-northeast-1.amazonaws.com/public/nuplan-v1.1/nuplan-maps-v1.1.zip
unzip -q nuplan-maps-v1.1.zip
rm nuplan-maps-v1.1.zip
mv nuplan-maps-v1.0/* . 2>/dev/null || true
rmdir nuplan-maps-v1.0 2>/dev/null || true

# --- 2. OpenScene `test`-split metadata/logs only (~476MB, no sensors) -----
cd "$DATASET_ROOT"
wget -q --show-progress https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1/openscene_metadata_test.tgz
tar -xzf openscene_metadata_test.tgz
rm openscene_metadata_test.tgz
# Official layout expects navsim_logs/test/*.pkl directly (no extra nesting).
mv openscene-v1.1/meta_datas/test navsim_logs/test
rmdir openscene-v1.1/meta_datas openscene-v1.1 2>/dev/null || true

# `sensor_blobs/test` is left empty on purpose (see note above); NAVSIM's
# SceneLoader only reads from it if the agent's SensorConfig requests
# sensor modalities.
mkdir -p "$DATASET_ROOT/sensor_blobs/test"

echo "Downloaded: $(ls "$DATASET_ROOT/navsim_logs/test" | wc -l) test-split logs, maps in $DATASET_ROOT/maps"
