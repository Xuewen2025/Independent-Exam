#!/usr/bin/env bash
# case1_navsim/dataset/install_navsim.sh
#
# Documents (and, run as-is, reproduces) every command used to set up a
# clean NAVSIM v1.1 environment for this project. This is exactly what
# was executed to build /home/ubuntu/navsim_workspace -- safe to re-run
# on a fresh machine, NOT idempotent-safe to blindly re-run here (it will
# re-clone/re-create things that already exist).
#
# Pinned version: tag v1.1, commit 0811876c274e8b058ab2be9b3dcd4d37bd23f177
# (see case1_navsim/dataset/navsim_v1_1.yaml).
set -euo pipefail

WORKSPACE=/home/ubuntu/navsim_workspace

# --- 1. Workspace layout (docs/install.md) --------------------------------
mkdir -p "$WORKSPACE"/{exp,dataset/maps,dataset/navsim_logs,dataset/sensor_blobs}

# --- 2. Clone the devkit and pin to v1.1 ----------------------------------
git clone https://github.com/autonomousvision/navsim.git "$WORKSPACE/navsim"
cd "$WORKSPACE/navsim"
git checkout v1.1
git log -1 --format="Pinned commit: %H (%ci)"
# Expected: 0811876c274e8b058ab2be9b3dcd4d37bd23f177 (2024-09-03)

# --- 3. Install Miniconda (if not already present) ------------------------
if ! command -v conda >/dev/null 2>&1 && [ ! -d /home/ubuntu/miniconda3 ]; then
    wget -q https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -O /tmp/miniconda_installer.sh
    bash /tmp/miniconda_installer.sh -b -p /home/ubuntu/miniconda3
    rm /tmp/miniconda_installer.sh
fi
CONDA=/home/ubuntu/miniconda3/bin/conda

# Accept conda's default-channel Terms of Service (required non-interactively).
$CONDA tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main
$CONDA tos accept --override-channels --channel https://repo.anaconda.com/pkgs/r

# --- 4. Create the official conda environment (environment.yml: python 3.9) ---
cd "$WORKSPACE/navsim"
$CONDA env create --name navsim -f environment.yml

# --- 5. Install the devkit itself in editable mode -------------------------
/home/ubuntu/miniconda3/envs/navsim/bin/pip install -e "$WORKSPACE/navsim"

# --- 6. Verify ---------------------------------------------------------------
source "$(dirname "$0")/setup_navsim_env.sh"
/home/ubuntu/miniconda3/envs/navsim/bin/python -c "
import importlib.metadata, torch
import navsim
from navsim.evaluate.pdm_score import pdm_score
print('navsim version:', importlib.metadata.version('navsim'))
print('navsim file:', navsim.__file__)
print('pdm_score module:', pdm_score.__module__)
print('torch:', torch.__version__, 'cuda available:', torch.cuda.is_available())
"
# Expected: navsim version: 1.1.0
#           pdm_score module: navsim.evaluate.pdm_score
