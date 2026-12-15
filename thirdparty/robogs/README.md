# Robo-GS: A Physics Consistent Spatial-Temporal Model for Robotic Arm with Hybrid Representation


## 📋 Table of Contents

- [Complete Pipeline](#🔄-complete-pipeline)
- [Citation](#📚-citation)


## 🔄 Complete Pipeline

### Data Layout

Use `<case>` as the experiment name:

```text
data/<case>/
  config/<case>_semantics.json
  initial_poses/<case>_initial.npy
  trajectories/<case>.npy

mjcf_asset/<robot>/
  robot.xml
  meshes/...

results/<case>/
```

The semantic config must contain `mjcf`, `initial_pose`, `trajectory`, `joint_names`, and `semantic_groups`. `joint_names` must match the MJCF joint names and the column order of the `.npy` pose files. `initial_poses/<case>_initial.npy` has shape `(D,)` or `(1, D)`, and `trajectories/<case>.npy` has shape `(T, D)` or `(B, T, D)`.

`semantic_groups` defines which Gaussian belongs to which rigid robot group. `items` is used for semantic assignment from MJCF bodies, meshes, or geoms; `driver_body` is used by 4D rendering to decide which MJCF body transform drives that group.

A minimal config:

```json
{
  "schema_version": 1,
  "mjcf": "../../../mjcf_asset/<robot>/robot.xml",
  "initial_pose": "../initial_poses/<case>_initial.npy",
  "trajectory": "../trajectories/<case>.npy",
  "joint_names": ["joint_1", "joint_2"],
  "semantic_groups": [
    {
      "id": 1,
      "name": "base",
      "driver_body": "base",
      "items": [
        {"body": "base", "meshes": ["base_mesh"]}
      ]
    }
  ]
}
```

### Step 1: Video to Images

```bash
python robogs/video2images.py \
  --video data/franka_allegro/full_r2s.MOV \
  --output data/franka_allegro/dataset
```

This writes `images`, `images_2`, `images_4`, and `images_8` under `data/franka_allegro/dataset`. The default `--num-frames 0` extracts all frames.

### Step 2: COLMAP Reconstruction

```bash
python robogs/run_colmap.py \
  --input data/franka_allegro/dataset/images \
  --output results/franka_allegro/raw_colmap_dataset
```

This copies the input images to `results/franka_allegro/raw_colmap_dataset/workspace/input`, then writes COLMAP's registered undistorted images to `results/franka_allegro/raw_colmap_dataset/images` and the sparse reconstruction to `results/franka_allegro/raw_colmap_dataset/sparse/0`.

### Step 3: Robot Masks

```bash
python robogs/segmentation/sam3_robot_masks.py \
  --image-dir results/franka_allegro/raw_colmap_dataset/images \
  --output-dir results/franka_allegro/masks \
  --overlay-dir results/franka_allegro/mask_overlays \
  --chunk-size 500 \
  --checkpoint-path <your-path-to-sam3-ckpt>
```

This writes binary masks to `results/franka_allegro/masks` and previews to `results/franka_allegro/mask_overlays`.

### Step 4: Filter COLMAP by Masks

```bash
python robogs/segmentation/filter_colmap_by_masks.py \
  --data-dir results/franka_allegro/raw_colmap_dataset \
  --mask-dir results/franka_allegro/masks \
  --output-data-dir results/franka_allegro/filtered_colmap \
  --stats-dir results/franka_allegro/colmap_filter \
  --copy-assets
```

This writes the robot-only dataset to `results/franka_allegro/filtered_colmap/images` and `results/franka_allegro/filtered_colmap/sparse/0`. Later 2DGS, semantic assignment, and 4D rendering commands use this filtered dataset.

### Step 5: Robot-Only 2DGS Training

```bash
python robogs/meshrecon/train.py \
  -s results/franka_allegro/filtered_colmap \
  -m results/franka_allegro/meshrecon_2dgs \
  --w_mask results/franka_allegro/masks \
  --lazy-load-images \
  --lambda_mask 0.1 \
  --iterations 7000 \
  --save_iterations 7000 \
  --test_iterations 7000
```

This writes Gaussians to `results/franka_allegro/meshrecon_2dgs/point_cloud/iteration_7000/point_cloud.ply`.

### Step 6: Prune Gaussians by Masks

```bash
python robogs/segmentation/prune_gaussians_by_masks.py \
  --input-ply results/franka_allegro/meshrecon_2dgs/point_cloud/iteration_7000/point_cloud.ply \
  --data-dir results/franka_allegro/filtered_colmap \
  --mask-dir results/franka_allegro/masks \
  --output-ply results/franka_allegro/meshrecon_2dgs_pruned/point_cloud.ply
```

### Step 7: Open3D Global Alignment and Semantic Assignment

```bash
python robogs/segmentation/run_open3d_semantic_assignment.py \
  --robot-semantic-config data/franka_allegro/config/franka_allegro_semantics.json \
  --robot-initial-pose data/franka_allegro/initial_poses/franka_allegro_initial.npy \
  --input-ply results/franka_allegro/meshrecon_2dgs_pruned/point_cloud.ply \
  --output-root results/franka_allegro/semantic_2dgs
```

This aligns the MJCF mesh directly to the Gaussian point cloud with Open3D
FPFH, global RANSAC, and point-to-plane ICP. It then writes
`results/franka_allegro/semantic_2dgs/scene_with_auto_semantics.ply` and
`results/franka_allegro/semantic_2dgs/stats.json`.

### Step 8: 4DGS Rendering

```bash
python robogs/4drender.py default \
  --data-dir results/franka_allegro/filtered_colmap \
  --semantic-ply-path results/franka_allegro/semantic_2dgs/scene_with_auto_semantics.ply \
  --semantic-transform-stats results/franka_allegro/semantic_2dgs/stats.json \
  --robot-semantic-config data/franka_allegro/config/franka_allegro_semantics.json \
  --robot-initial-pose data/franka_allegro/initial_poses/franka_allegro_initial.npy \
  --robot-joint-trajectory data/franka_allegro/trajectories/franka_allegro.npy \
  --output-dir results/franka_allegro/eval_4dgs \
  --export-video
```

The renderer transforms Gaussians from the scene/COLMAP frame into the MJCF robot frame, applies MuJoCo FK using the target trajectory, transforms the dynamic Gaussians back to the scene frame, and renders them through the dataset cameras.


## 📚 Citation

This work is modified from:

```bibtex
@misc{lou2024robogsphysicsconsistentspatialtemporal,
  title={Robo-GS: A Physics Consistent Spatial-Temporal Model for Robotic Arm with Hybrid Representation}, 
  author={Haozhe Lou and Yurong Liu and Yike Pan and Yiran Geng and Jianteng Chen and Wenlong Ma and Chenglong Li and Lin Wang and Hengzhen Feng and Lu Shi and Liyi Luo and Yongliang Shi},
  year={2024},
  eprint={2408.14873},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2408.14873}, 
}
```
