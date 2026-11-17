"""
case1_navsim/planners/navsim_ego_status_mlp_planner.py

`PlannerInterface` adapter wrapping NAVSIM's official `EgoStatusMLPAgent`,
instantiated from the devkit's own (unmodified) hydra config
(navsim/planning/script/config/common/agent/ego_status_mlp_agent.yaml),
loaded with an official pretrained checkpoint. Model architecture and
hyperparameters are taken verbatim from that config -- nothing is
rewritten here.

Checkpoint provenance (one official seed, as required):
    file:   ego_status_mlp_seed_0.ckpt
    source: https://huggingface.co/autonomousvision/navsim_baselines
            (repo path: ego_status_mlp/ego_status_mlp_seed_0.ckpt)
    sha256: 87d75b0f43d077ac3531370d7cccac98656d4e9b5ce5fa6618e28b7358b3a86b
See case1_navsim/planners/planners.yaml for the single source of truth on this.

IMPORTANT (environment): imports `navsim`; run inside the dedicated
`navsim` conda environment (see case1_navsim/dataset/install_navsim.sh).
"""

from __future__ import annotations

import os
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.agents.ego_status_mlp_agent import EgoStatusMLPAgent
from case1_navsim.planners.navsim_agent_adapter import NavsimAgentAdapter

_AGENT_CONFIG_RELATIVE_PATH = "navsim/planning/script/config/common/agent/ego_status_mlp_agent.yaml"


def _official_agent_config_path() -> Path:
    devkit_root = os.environ.get("NAVSIM_DEVKIT_ROOT")
    if not devkit_root:
        raise RuntimeError("NAVSIM_DEVKIT_ROOT is not set. Source case1_navsim/dataset/setup_navsim_env.sh first.")
    return Path(devkit_root) / _AGENT_CONFIG_RELATIVE_PATH


class NavsimEgoStatusMlpPlanner(NavsimAgentAdapter):
    """Learned, ego-status-only ("blind") baseline: an MLP over ego
    velocity, acceleration, and driving command -- no perception input
    at all. Trained via imitation learning (L1 loss on future poses).
    Needs no sensor data (`SensorConfig.build_no_sensors()`).
    """

    def __init__(self, checkpoint_path: str) -> None:
        checkpoint_path = str(checkpoint_path)
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(
                f"EgoStatusMLP checkpoint not found at {checkpoint_path!r}. "
                "See case1_navsim/planners/planners.yaml / README for the official download command."
            )

        cfg = OmegaConf.load(_official_agent_config_path())
        cfg.checkpoint_path = checkpoint_path
        agent: EgoStatusMLPAgent = instantiate(cfg)

        super().__init__(
            navsim_agent=agent,
            declared_goal="None",
            training_objective="imitation_learning",
        )
