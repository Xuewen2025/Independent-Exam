#!/usr/bin/env bash
# case1_navsim/dataset/download_navtest_full_sensors.sh
#
# Full navtest sensor data (all 136 official navtest logs, 12146 scenes):
# streams all 32 camera + 32 LiDAR OpenScene test shards (~217GB of traffic)
# through tar, keeping ONLY files of the official navtest logs
# (navsim/.../scene_filter/navtest.yaml -> log_names). Resumable: finished
# shards are recorded in $STATE and skipped; already-extracted files are kept
# (--skip-old-files), so shards 0-2 (partially extracted earlier) are simply
# completed.
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/setup_navsim_env.sh"

OUT_DIR="$SCRIPT_DIR/logs"
STATE="$OUT_DIR/shards_done.txt"
PATTERNS="$SCRIPT_DIR/navtest_member_patterns.txt"
mkdir -p "$OUT_DIR"; touch "$STATE"
BASE=https://huggingface.co/datasets/OpenDriveLab/OpenScene/resolve/main/openscene-v1.1

/home/ubuntu/miniconda3/envs/navsim/bin/python - "$PATTERNS" <<'PY'
import os, sys
from omegaconf import OmegaConf
cfg = OmegaConf.load(os.environ["NAVSIM_DEVKIT_ROOT"] + "/navsim/planning/script/config/common/train_test_split/scene_filter/navtest.yaml")
with open(sys.argv[1], "w") as f:
    for log in sorted(cfg.log_names):
        f.write(f"openscene-v1.1/sensor_blobs/test/{log}/*\n")
PY

for i in $(seq 0 31); do
  for kind in camera lidar; do
    name="openscene_sensor_test_${kind}_${i}"
    if grep -qx "$name" "$STATE"; then echo "skip $name"; continue; fi
    echo "$(date -u +%FT%TZ) start $name"
    curl -sSfL --retry 5 --retry-delay 10 "$BASE/openscene_sensor_test_${kind}/${name}.tgz" \
      | tar -xz --strip-components=1 -C "$OPENSCENE_DATA_ROOT" --skip-old-files --wildcards -T "$PATTERNS" \
      || { rc=$?; [ $rc -eq 2 ] && echo "note: $name had no matching navtest members (tar rc=2)" || exit $rc; }
    echo "$name" >> "$STATE"
    echo "$(date -u +%FT%TZ) done $name ($(du -sh "$OPENSCENE_DATA_ROOT/sensor_blobs/test" | cut -f1) kept)"
  done
done
echo "ALL SHARDS DONE"
