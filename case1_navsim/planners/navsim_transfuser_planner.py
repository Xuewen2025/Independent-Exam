"""
case1_navsim/planners/navsim_transfuser_planner.py

`PlannerInterface` adapter wrapping NAVSIM's official `TransfuserAgent`
(camera + LiDAR sensor-fusion planner), instantiated from the devkit's
own (unmodified) hydra config
(navsim/planning/script/config/common/agent/transfuser_agent.yaml),
loaded with an official pretrained checkpoint. The camera/LiDAR
preprocessing (`TransfuserFeatureBuilder`) and model architecture
(`TransfuserModel`/`TransfuserConfig`) are used exactly as shipped --
nothing is rewritten here.

Checkpoint provenance (one official seed, as required):
    file:   transfuser_seed_0.ckpt
    source: https://huggingface.co/autonomousvision/navsim_baselines
            (repo path: transfuser/transfuser_seed_0.ckpt)
    sha256: cfe7e2410a3409b3291e20b6b765e6b1a53cccd7ba5471f17dd0acb00e38faf3
See case1_navsim/planners/planners.yaml for the single source of truth on this.

IMPORTANT: unlike the other two baselines, this agent requires real
camera + LiDAR sensor data (`SensorConfig.build_all_sensors(include=[3])`,
i.e. all 8 cameras + merged LiDAR point cloud for the current frame).
The scene/log evaluated must have `sensor_blobs` actually downloaded --
see README.md, "Three-planner comparison", for which log/shard this
project has fetched sensor data for.

Inference runs on CPU, matching the official (unmodified)
`AbstractAgent.compute_trajectory` / `TransfuserAgent` code path exactly
(neither moves the model or features to GPU); this project does not
add `.cuda()` calls here precisely to preserve that original behavior.

IMPORTANT (environment): imports `navsim`; run inside the dedicated
`navsim` conda environment (see case1_navsim/dataset/install_navsim.sh).
"""

from __future__ import annotations

import os
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.agents.transfuser.transfuser_agent import TransfuserAgent
from case1_navsim.planners.navsim_agent_adapter import NavsimAgentAdapter

_AGENT_CONFIG_RELATIVE_PATH = "navsim/planning/script/config/common/agent/transfuser_agent.yaml"


def _official_agent_config_path() -> Path:
    devkit_root = os.environ.get("NAVSIM_DEVKIT_ROOT")
    if not devkit_root:
        raise RuntimeError("NAVSIM_DEVKIT_ROOT is not set. Source case1_navsim/dataset/setup_navsim_env.sh first.")
    return Path(devkit_root) / _AGENT_CONFIG_RELATIVE_PATH


class NavsimTransfuserPlanner(NavsimAgentAdapter):
    """TransFuser: a camera+LiDAR sensor-fusion planner (CNN backbones
    fused via a Transformer), trained with imitation learning plus
    auxiliary BEV-segmentation / detection losses.
    """

    def __init__(self, checkpoint_path: str) -> None:
        checkpoint_path = str(checkpoint_path)
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                f"Transfuser checkpoint not found at {checkpoint_path!r}. "
                "See case1_navsim/planners/planners.yaml / README for the official download command."
            )

        cfg = OmegaConf.load(_official_agent_config_path())
        cfg.checkpoint_path = checkpoint_path
        agent: TransfuserAgent = instantiate(cfg)

        super().__init__(
            navsim_agent=agent,
            declared_goal="None",
            training_objective="imitation_learning",
        )
