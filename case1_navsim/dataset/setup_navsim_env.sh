#!/usr/bin/env bash
# case1_navsim/dataset/setup_navsim_env.sh
#
# Exports the environment variables required by the NAVSIM v1.1 devkit
# (docs/install.md, step 2), matching the single source of truth in
# case1_navsim/dataset/navsim_v1_1.yaml. Source this before running any
# general_eval/*, planners/*, or scripts/*_navsim*/*pdm_score* code:
#
#   source case1_navsim/dataset/setup_navsim_env.sh
#
# This script only *exports variables*; it does not install anything or
# activate the conda environment (see install_navsim.sh for that).

export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
export NUPLAN_MAPS_ROOT="/home/ubuntu/navsim_workspace/dataset/maps"
export NAVSIM_EXP_ROOT="/home/ubuntu/navsim_workspace/exp"
export NAVSIM_DEVKIT_ROOT="/home/ubuntu/navsim_workspace/navsim"
export OPENSCENE_DATA_ROOT="/home/ubuntu/navsim_workspace/dataset"

echo "NAVSIM environment variables set:"
echo "  NUPLAN_MAP_VERSION  = $NUPLAN_MAP_VERSION"
echo "  NUPLAN_MAPS_ROOT    = $NUPLAN_MAPS_ROOT"
echo "  NAVSIM_EXP_ROOT     = $NAVSIM_EXP_ROOT"
echo "  NAVSIM_DEVKIT_ROOT  = $NAVSIM_DEVKIT_ROOT"
echo "  OPENSCENE_DATA_ROOT = $OPENSCENE_DATA_ROOT"
