# Planners

Every planner is wrapped as a `PlannerInterface` (`planner_interface.py`) by an adapter and registered by key in
`planners.yaml` (builder class, checkpoint path, source, sha256). `registry.py` builds a planner from its key.
Learned planners run on the GPU (`PLANNER_DEVICE` overrides; cudnn deterministic).

Checkpoints are **not in the repo**; they live in `/home/ubuntu/navsim_workspace/checkpoints/` (7.4 GB):

| Key | Planner | Training | Checkpoint (under `navsim_workspace/checkpoints/`) | Source | sha256 (prefix) |
|---|---|---|---|---|---|
| `constant_velocity` | NAVSIM ConstantVelocityAgent | none (rule) | — | NAVSIM devkit | — |
| `ego_status_mlp` | NAVSIM EgoStatusMLPAgent | IL | `ego_status_mlp/ego_status_mlp_seed_0.ckpt` | [autonomousvision/navsim_baselines](https://huggingface.co/autonomousvision/navsim_baselines) | `87d75b0f43d077ac` |
| `transfuser` | NAVSIM TransfuserAgent | IL | `transfuser/transfuser_seed_0.ckpt` | autonomousvision/navsim_baselines | `cfe7e2410a3409b3` |
| `ltf` | Latent TransFuser | IL | `ltf/ltf_seed_0.ckpt` | autonomousvision/navsim_baselines | `d08e97ba6beb9374` |
| `diffusiondrive` | DiffusionDrive | IL | `diffusiondrive/diffusiondrive_navsim_88p1_PDMS` | [hustvl/DiffusionDrive](https://huggingface.co/hustvl/DiffusionDrive) | `008ffc39cc6c57ff` |
| `diffusiondrive_v2` | DiffusionDriveV2 (selector) | RL, reward = PDMS | `diffusiondrive_v2/diffusiondrivev2_sel.ckpt` | [hustvl/DiffusionDriveV2](https://huggingface.co/hustvl/DiffusionDriveV2) | `452c4e0dd328c49b` |
| `recogdrive_il` | ReCogDrive 2B, diffusion planner | IL | `recogdrive/ReCogDrive_Diffusion_Planner_2B_IL.ckpt` (+ `ReCogDrive-VLM-2B/`) | [owl10/ReCogDrive-2B-IL](https://huggingface.co/owl10/ReCogDrive-2B-IL) | `4569221da6962d4e` |
| `recogdrive_rl` | ReCogDrive 2B, diffusion planner | RL, reward = PDMS | `recogdrive/ReCogDrive_Diffusion_Planner_2B_RL.ckpt` | [owl10/ReCogDrive-2B-RL](https://huggingface.co/owl10/ReCogDrive-2B-RL) | `23fb949b10387efe` |

Also needed: `timm_resnet34_a1_in1k/` (image backbone weights, 84 MB) and `diffusiondrive_v2/diffusiondrivev2_rl.ckpt`
(not evaluated). Full hashes and URLs are in `planners.yaml`; ReCogDrive's download script and `SHA256SUMS` are in
`navsim_workspace/checkpoints/recogdrive/`.

- `third_party/`: vendored model code of DiffusionDrive, DiffusionDriveV2 and ReCogDrive (licenses inside, provenance
  and patches in `third_party/PROVENANCE.md`), plus the k-means anchor file.
- `training_cards/`: one YAML per planner describing its training objectives, losses, explicit metrics and reward
  terms, taken from the paper and official code only. This is the input of IE stage 6 (lineage decontamination).
- ReCogDrive needs the `recogdrive` conda env (`/home/ubuntu/miniconda3/envs/recogdrive`, a `navsim` clone with
  transformers 4.37.2). Its trajectory cache is
  `results/quantitative/goal_exam_full/recogdrive_cache/`.
