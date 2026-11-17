"""
case1_navsim/planners/recogdrive_planner.py

`PlannerInterface` adapters for ReCogDrive (xiaomi-research/recogdrive, ICLR 2026; vendored under
planners/third_party/recogdrive, see PROVENANCE.md), the 2B controlled pair used for the metric-
overfitting experiment:

  recogdrive_il  ReCogDrive-Base-IL  frozen ReCogDrive-VLM-2B + DiT diffusion planner, imitation (86.5 PDMS reported)
  recogdrive_rl  ReCogDrive-Base-RL  same VLM, planner initialised from IL + DiffGRPO with reward = official PDMS (90.8)

Configured exactly as upstream scripts/evaluation/run_recogdrive_agent_pdm_score_evaluation_2b.sh:
cam_type=single, vlm_type=internvl, dit_type=small, vlm_size=small, sampling_method=ddim, grpo=False,
cache_hidden_state=False (the VLM runs online on the front camera).

Only glue for the UNMODIFIED NAVSIM devkit v1.1:
  * upstream's fork stores camera *paths* in AgentInput (load_image_path=True) and the agent passes the
    path to InternVL's `load_image`. Devkit v1.1 stores the decoded image array instead, so the adapter
    loads only cam_f0 of the current frame and feeds that array through the same preprocessing
    (`Image.fromarray(np.array(Image.open(jpg)))` is the identical RGB image);
  * every `compute_trajectory` runs under a fixed torch seed (the diffusion sampler draws noise), as for
    DiffusionDrive, so repeated passes (general_eval, extraction) give the same plan.

Needs the `recogdrive` conda env (navsim env clone + transformers==4.37.2, see
case1_navsim/results/quantitative/goal_exam_full/RUN_goodhart.md).
"""

from __future__ import annotations

import itertools
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from navsim.common.dataclasses import SensorConfig
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

import case1_navsim.planners.third_party  # noqa: F401  (fork shims)
from case1_navsim.planners.diffusiondrive_planner import _seeded
from case1_navsim.planners.navsim_agent_adapter import NavsimAgentAdapter
from case1_navsim.planners.third_party.recogdrive import recogdrive_agent as _ra
from case1_navsim.planners.third_party.recogdrive.utils import internvl_preprocess as _pre

VLM_PATH = Path("/home/ubuntu/navsim_workspace/checkpoints/recogdrive/ReCogDrive-VLM-2B")
_IMAGES = {}  # in-memory "paths" -> front-camera arrays of the scene being planned
_counter = itertools.count()


def _load_image(image_file, input_size=448, max_num=12):
    """upstream utils.internvl_preprocess.load_image, also accepting an in-memory front-camera array."""
    if image_file not in _IMAGES:
        return _pre.load_image(image_file, input_size=input_size, max_num=max_num)
    image = Image.fromarray(_IMAGES.pop(image_file)).convert("RGB")
    transform = _pre.build_transform(input_size=input_size)
    images = _pre.dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    return torch.stack([transform(im) for im in images])


_ra.load_image = _load_image


class _V11ReCogDriveAgent(_ra.ReCogDriveAgent):
    def get_sensor_config(self) -> SensorConfig:
        # only the current-frame front camera is used (the VLM prompt says "front camera view")
        return SensorConfig(cam_f0=[3], cam_l0=False, cam_l1=False, cam_l2=False, cam_r0=False, cam_r1=False, cam_r2=False, cam_b0=False, lidar_pc=False)

    trajectory_cache = None  # optional _TrajectoryCache (env RECOGDRIVE_TRAJ_CACHE_DIR)

    def compute_trajectory(self, agent_input):
        if self.trajectory_cache is not None:
            return self.trajectory_cache.get_or_compute(agent_input, self._compute_trajectory)
        return self._compute_trajectory(agent_input)

    def _compute_trajectory(self, agent_input):
        cam = agent_input.cameras[-1].cam_f0
        key = f"mem://front_camera/{next(_counter)}"
        _IMAGES[key] = np.asarray(cam.image)
        image, cam.image = cam.image, key  # upstream builder reads str(cameras[-1].cam_f0.image)
        try:
            return super().compute_trajectory(agent_input)
        finally:
            cam.image = image
            _IMAGES.pop(key, None)

    def initialize(self) -> None:
        ckpt = torch.load(self.checkpoint_path, map_location="cpu")["state_dict"]
        keys = {(k[len("agent."):] if k.startswith("agent.") else k) for k in ckpt}
        head = {f"action_head.{k}" for k in self.action_head.state_dict()}
        missing = sorted(head - keys)
        if missing:  # upstream loads with strict=False and silently skips; refuse a partial planner
            raise RuntimeError(f"{self.checkpoint_path}: {len(missing)} action-head tensors missing, e.g. {missing[:3]}")
        super().initialize()


class _TrajectoryCache:
    """Persistent plan cache keyed by the planner's full input (front-camera pixels + ego statuses).

    Inference is deterministic (fixed seed), so a cached plan IS the plan the model computes for the
    same input; general_eval and goal-exam extraction then run the 2B VLM once per scene instead of twice.
    """

    def __init__(self, path: Path) -> None:
        import sqlite3

        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), timeout=60)
        self.db.execute("CREATE TABLE IF NOT EXISTS plans (key TEXT PRIMARY KEY, poses BLOB)")

    @staticmethod
    def key(agent_input) -> str:
        import hashlib

        h = hashlib.sha256(np.ascontiguousarray(agent_input.cameras[-1].cam_f0.image).tobytes())
        for e in agent_input.ego_statuses:
            for v in (e.ego_pose, e.ego_velocity, e.ego_acceleration, e.driving_command):
                h.update(np.asarray(v, dtype=np.float64).tobytes())
        return h.hexdigest()

    def get_or_compute(self, agent_input, compute):
        from navsim.common.dataclasses import Trajectory

        k = self.key(agent_input)
        row = self.db.execute("SELECT poses FROM plans WHERE key = ?", (k,)).fetchone()
        if row is not None:
            return Trajectory(np.frombuffer(row[0], dtype=np.float32).reshape(8, 3).copy())
        traj = compute(agent_input)
        self.db.execute("INSERT OR REPLACE INTO plans VALUES (?, ?)", (k, np.asarray(traj.poses, dtype=np.float32).tobytes()))
        self.db.commit()
        return traj


class _ReCogDrivePlanner(NavsimAgentAdapter):
    TRAINING_OBJECTIVE = ""

    def __init__(self, checkpoint_path: str) -> None:
        for p in (checkpoint_path, VLM_PATH / "model.safetensors"):
            if not Path(p).is_file():
                raise FileNotFoundError(f"required file missing: {p}")
        agent = _V11ReCogDriveAgent(
            trajectory_sampling=TrajectorySampling(time_horizon=4, interval_length=0.5),
            vlm_path=str(VLM_PATH),
            checkpoint_path=str(checkpoint_path),
            cam_type="single",
            vlm_type="internvl",
            dit_type="small",
            sampling_method="ddim",
            cache_mode=False,
            cache_hidden_state=False,
            grpo=False,
            vlm_size="small",
        )
        agent._compute_trajectory = _seeded(agent._compute_trajectory)
        cache_dir = os.environ.get("RECOGDRIVE_TRAJ_CACHE_DIR")
        if cache_dir:
            agent.trajectory_cache = _TrajectoryCache(Path(cache_dir) / f"{Path(checkpoint_path).stem}.sqlite")
        super().__init__(navsim_agent=agent, declared_goal="None", training_objective=self.TRAINING_OBJECTIVE)


class ReCogDriveILPlanner(_ReCogDrivePlanner):
    TRAINING_OBJECTIVE = "vlm_pretraining+imitation_learning"


class ReCogDriveRLPlanner(_ReCogDrivePlanner):
    TRAINING_OBJECTIVE = "vlm_pretraining+imitation_learning+rl_pdms_reward"
