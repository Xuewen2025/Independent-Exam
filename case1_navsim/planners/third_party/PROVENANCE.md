# Vendored third-party planner code

Copied verbatim on 2026-10-15 from https://github.com/hustvl/DiffusionDriveV2 @ 1cd12a1e155c34dcc471261835444c8d5587580b:
- `navsim/agents/diffusiondrive` -> `diffusiondrive/` (identical, ignoring line endings, to
  https://github.com/hustvl/DiffusionDrive @ 9b52ed0ec06b073d82d6f392ab084c7b301c8681)
- `navsim/agents/diffusiondrivev2` -> `diffusiondrivev2/`
- `kmeans_navsim_traj_20.npy` (repo root; plan anchors)

Only modification: imports `navsim.agents.diffusiondrive[v2]` -> `planners.third_party.diffusiondrive[v2]`
(so the code runs against the UNMODIFIED NAVSIM devkit v1.1), plus empty `__init__.py` files.
Any further change is listed below.

Licenses: DiffusionDrive MIT, DiffusionDriveV2 upstream LICENSE (copied alongside).

## Modifications beyond the import rewrite
1. `diffusiondrivev2/diffusiondrivev2_model_sel.py`, `forward_test_rl`: the line
   `return {"trajectory": traj_to_score[:,-1]}` is UNCOMMENTED, exactly as upstream
   docs/train_eval.md instructs for the official `run_pdm_score.py` evaluation. Without it the
   method computes ground-truth PDM rewards (training-time logging) and returns no trajectory.
   Trajectory selection itself uses the model's LEARNED NC/EP/DAC/TTC/C score heads (no oracle).
2. `navsim.evaluate.pdm_score.pdm_score_para` (fork-only, used only by training/logging code that is
   now unreachable at inference) is provided by `planners/third_party/_navsim_fork_shims.py`, which
   raises if it is ever called.
3. `diffusiondrivev2/diffusiondrivev2_model_sel.py` line ~910: the CWD-relative path
   `navsim/planning/script/config/pdm_scoring/default_scoring_parameters.yaml` is resolved against
   `$NAVSIM_DEVKIT_ROOT` (the file is byte-identical in the fork and the official devkit). The scorer
   it builds is only used by the (unreachable) training/logging reward code.

## ReCogDrive (added 2026-10-25)
Copied verbatim on 2026-10-25 from https://github.com/xiaomi-research/recogdrive @ 5831ee83c7a6a40bf6919715b96b0e9ba2b48335:
- `navsim/agents/recogdrive` -> `recogdrive/` (+ upstream LICENSE). No source file modified: all intra-package
  imports are relative and the absolute `navsim.*` imports exist unchanged in devkit v1.1.
Glue lives outside the vendored tree, in `planners/recogdrive_planner.py`: the fork's camera-path mode
(`load_image_path=True`) is replaced by feeding the v1.1 front-camera array through upstream's own InternVL
preprocessing (module attribute `recogdrive_agent.load_image` is rebound), a fixed inference seed, and a
strict check that every action-head tensor is present in the checkpoint (upstream loads with strict=False).
