"""
case1_navsim/planners/diffusiondrive_planner.py

`PlannerInterface` adapters for the third-party DiffusionDrive family
(vendored, see planners/third_party/PROVENANCE.md), instantiated from the
upstream hydra agent configs (diffusiondrive_agent.yaml,
diffusiondrivev2_sel_agent.yaml -- copied verbatim into this module as
dicts) with official HuggingFace checkpoints:

  diffusiondrive     hustvl/DiffusionDrive   diffusiondrive_navsim_88p1_PDMS
                     truncated-diffusion planner (ResNet-34 camera+LiDAR
                     TransFuser backbone), imitation learning.
  diffusiondrive_v2  hustvl/DiffusionDriveV2 diffusiondrivev2_sel.ckpt
                     DiffusionDrive fine-tuned with RL (reward = official
                     PDMS) + a mode selector whose learned NC/EP/DAC/TTC/C
                     heads are trained on PDM sub-scores.

Only machine-specific config paths are overridden (upstream defaults point
into the authors' home directories): the timm ResNet-34 weights
(`bkb_path`, only used to construct the backbone before the checkpoint is
loaded) and the k-means plan anchors (`plan_anchor_path`).

Determinism: both models sample diffusion noise. Upstream evaluation does
not seed it; here every `compute_trajectory` call runs under
`torch.manual_seed(INFERENCE_SEED)` so the same scene always yields the
same plan (reproducible general_eval / goal-exam extraction).

Inference runs on CPU, exactly like the official NAVSIM
`AbstractAgent.compute_trajectory` path used for TransFuser.
"""

from __future__ import annotations

import functools
from pathlib import Path

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

import case1_navsim.planners.third_party  # noqa: F401  (installs the fork shims before vendored imports)
from case1_navsim.planners.navsim_agent_adapter import NavsimAgentAdapter

THIRD_PARTY_DIR = Path(__file__).resolve().parent / "third_party"
PLAN_ANCHORS = THIRD_PARTY_DIR / "kmeans_navsim_traj_20.npy"
TIMM_RESNET34 = Path("/home/ubuntu/navsim_workspace/checkpoints/timm_resnet34_a1_in1k/pytorch_model.bin")
INFERENCE_SEED = 0

_TRAJECTORY_SAMPLING = {
    "_target_": "nuplan.planning.simulation.trajectory.trajectory_sampling.TrajectorySampling",
    "_convert_": "all",
    "time_horizon": 4,
    "interval_length": 0.5,
}

# upstream navsim/planning/script/config/common/agent/*.yaml, verbatim except the module path
UPSTREAM_AGENT_CONFIGS = {
    "diffusiondrive": {
        "_target_": "case1_navsim.planners.third_party.diffusiondrive.transfuser_agent.TransfuserAgent",
        "_convert_": "all",
        "config": {
            "_target_": "case1_navsim.planners.third_party.diffusiondrive.transfuser_config.TransfuserConfig",
            "_convert_": "all",
            "trajectory_sampling": _TRAJECTORY_SAMPLING,
            "latent": False,
        },
        "checkpoint_path": None,
        "lr": 6e-4,
    },
    "diffusiondrive_v2": {
        "_target_": "case1_navsim.planners.third_party.diffusiondrivev2.diffusiondrivev2_sel_agent.Diffusiondrivev2_Sel_Agent",
        "_convert_": "all",
        "config": {
            "_target_": "case1_navsim.planners.third_party.diffusiondrivev2.diffusiondrivev2_sel_config.TransfuserConfig",
            "_convert_": "all",
            "trajectory_sampling": _TRAJECTORY_SAMPLING,
            "latent": False,
        },
        "checkpoint_path": None,
        "lr": 2e-4,
    },
}


def _seeded(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(INFERENCE_SEED)
            return fn(*args, **kwargs)

    return wrapper


class _DiffusionDriveFamilyPlanner(NavsimAgentAdapter):
    KEY: str = ""
    TRAINING_OBJECTIVE: str = ""

    def __init__(self, checkpoint_path: str) -> None:
        checkpoint_path = str(checkpoint_path)
        for p in (checkpoint_path, PLAN_ANCHORS, TIMM_RESNET34):
            if not Path(p).is_file():
                raise FileNotFoundError(f"{self.KEY}: required file missing: {p}")
        cfg = OmegaConf.create(UPSTREAM_AGENT_CONFIGS[self.KEY])
        cfg.checkpoint_path = checkpoint_path
        cfg.config.bkb_path = str(TIMM_RESNET34)
        cfg.config.plan_anchor_path = str(PLAN_ANCHORS)
        agent = instantiate(cfg)
        agent.compute_trajectory = _seeded(agent.compute_trajectory)
        super().__init__(navsim_agent=agent, declared_goal="None", training_objective=self.TRAINING_OBJECTIVE)


class DiffusionDrivePlanner(_DiffusionDriveFamilyPlanner):
    KEY = "diffusiondrive"
    TRAINING_OBJECTIVE = "imitation_learning"


class DiffusionDriveV2Planner(_DiffusionDriveFamilyPlanner):
    KEY = "diffusiondrive_v2"
    TRAINING_OBJECTIVE = "imitation_learning+rl_pdms_reward+pdm_subscore_selector"
