"""
case1_navsim/planners/navsim_ltf_planner.py

`PlannerInterface` adapter for the official NAVSIM Latent TransFuser
(LTF): the devkit's own `TransfuserAgent` and unmodified
transfuser_agent.yaml with `config.latent: True` -- the official baseline
recipe, in which the LiDAR branch is replaced by a learned latent
(camera-only at inference). Official checkpoint:

    file:   ltf_seed_0.ckpt
    source: https://huggingface.co/autonomousvision/navsim_baselines (ltf/ltf_seed_0.ckpt)
    sha256: d08e97ba6beb937412697d619171553041622859e026a06935a2e0e118e6309d

Inference on CPU, like the TransFuser adapter.
"""

from __future__ import annotations

from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from case1_navsim.planners.navsim_agent_adapter import NavsimAgentAdapter
from case1_navsim.planners.navsim_transfuser_planner import _official_agent_config_path


class NavsimLtfPlanner(NavsimAgentAdapter):
    """Latent TransFuser: TransFuser with a latent LiDAR query (camera-only input), imitation learning
    plus the same auxiliary BEV-segmentation / detection losses."""

    def __init__(self, checkpoint_path: str) -> None:
        checkpoint_path = str(checkpoint_path)
        if not Path(checkpoint_path).is_file():
            raise FileNotFoundError(f"LTF checkpoint not found at {checkpoint_path!r}")
        cfg = OmegaConf.load(_official_agent_config_path())
        cfg.config.latent = True
        cfg.checkpoint_path = checkpoint_path
        agent = instantiate(cfg)
        super().__init__(navsim_agent=agent, declared_goal="None", training_objective="imitation_learning")
