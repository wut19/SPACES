# Third-Party Notices

SPACES's own code is released under the **Apache License 2.0** (see `LICENSE`),
except for the two files listed under [Files derived from third-party code](#files-derived-from-third-party-code).
SPACES also depends on and/or redistributes the third-party components listed
below. **Each component remains governed by its own license.** Several of these
allow only noncommercial or research use (ProPainter, the Inria/GRAPHDECO
rasterizers in Robo-GS, DexGraspNet) or carry additional use restrictions (SAM 3,
Robo-GS), so the full pipeline that uses them can only be run for noncommercial
research.

Model weights (SAM 3, ProPainter, RoboGS Gaussians, trained policies) are **not**
redistributed in this repository — see [`docs/installation.md`](docs/installation.md) for how to obtain them. Those
weights carry their own licenses from their respective providers.

## Submodules under `thirdparty/` (fetched, not vendored)

These are pinned to exact upstream commits via `.gitmodules`; run
`git submodule update --init --recursive` to fetch them. Their source is **not**
copied into this repository.

| Component | Upstream | Pinned commit | License |
|-----------|----------|---------------|---------|
| gsplat | https://github.com/nerfstudio-project/gsplat | `ec3e715f5733df90d804843c7246e725582df10c` | Apache-2.0 |
| fused-ssim | https://github.com/rahul-goel/fused-ssim | `1272e21a282342e89537159e4bad508b19b34157` | MIT |
| pycolmap (rmbrualla) | https://github.com/rmbrualla/pycolmap | `cc7ea4b7301720ac29287dbe450952511b32125e` | MIT |
| ProPainter | https://github.com/sczhou/ProPainter | `e870e79321c31b733e2031af5aa2fb1fe3ac7eec` | **S-Lab License 1.0 (noncommercial)** |

`gsplat` additionally pulls in **GLM** (https://github.com/g-truc/glm) as its own
nested submodule (The Happy Bunny License / MIT).

> **ProPainter is noncommercial.** Its S-Lab License 1.0 restricts use to
> non-commercial research, so the inpainting stage that runs it can only be used for
> noncommercial research.

## Vendored under `thirdparty/` (source included in this repository)

These are kept in-tree because SPACES modifies them substantially (robogs) or
could not be pinned to a single reproducible upstream commit (sam3).

### `thirdparty/sam3` — SAM 3 (Segment Anything Model 3)

- Upstream: https://github.com/facebookresearch/sam3
- License: **Meta SAM License** — see `thirdparty/sam3/LICENSE`. Review Meta's
  terms (including any acceptable-use policy) before use.
- Used by the masking stage (`spaces.masking`).

### `thirdparty/robogs` — Robo-GS (modified)

- Derived from **Robo-GS: A Physics Consistent Spatial-Temporal Model for Robotic
  Arm with Hybrid Representation**, Lou et al., 2024 (arXiv:2408.14873,
  project: robostudioapp.com).
- SPACES modifies this component substantially (rendering pipeline, embodiment
  assets, FK binding, two-camera single-deform rendering).
- **License: not specified by the upstream project.** No explicit open-source
  license accompanies the original Robo-GS release. This vendored, modified copy
  is included for research reproducibility only. If you intend to use or
  redistribute it beyond noncommercial research, please contact the Robo-GS
  authors for licensing terms.
- `thirdparty/robogs` bundles small CUDA/C++ rasterization extensions
  (`diff-surfel-rasterization`, `simple-knn`) that originate from the
  3D Gaussian Splatting / Gaussian Surfel line of work; see their headers for the
  original Inria/GRAPHDECO research-only terms.

If you cite the SPACES rendering, please also cite Robo-GS:

```bibtex
@misc{lou2024robogsphysicsconsistentspatialtemporal,
  title  = {Robo-GS: A Physics Consistent Spatial-Temporal Model for Robotic Arm with Hybrid Representation},
  author = {Lou et al.},
  year   = {2024},
  eprint = {2408.14873},
  archivePrefix = {arXiv},
  url    = {https://arxiv.org/abs/2408.14873}
}
```

## Files derived from third-party code

These files of `src/spaces/` adapt code from the projects below and keep those
projects' licenses instead of Apache-2.0; each carries the upstream notice at its top.

| File | Derived from | License |
|------|--------------|---------|
| `src/spaces/cei/mujoco_robot_model.py` | [DexGraspNet](https://github.com/PKU-EPIC/DexGraspNet) `grasp_generation/utils/hand_model.py` and `rot6d.py` (through DiffuCE) | **CC BY-NC 4.0 (noncommercial)** |
| `src/spaces/inpainting/propainter_engine.py` | [ProPainter](https://github.com/sczhou/ProPainter) `inference_propainter.py` and its web demo's `base_inpainter.py` | **S-Lab License 1.0 (noncommercial)** |

## Robot models added for the simulation test bed

The simulation test bed (`spaces.sim`, see [`docs/sim.md`](docs/sim.md)) adds robot
models built from the upstream descriptions below. Where the upstream ships a license
file, a copy sits next to the meshes; each new robot's `mjcf/PROVENANCE.md` lists the
pinned commit and what the build script changed.

| Assets | Upstream | Pinned commit | License |
|--------|----------|---------------|---------|
| `assets/xarm7_dex3-1/mjcf/assets/xarm7` (UFACTORY xArm7) | [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) `ufactory_xarm7` | `370c43965323c0944b433b202aac5058b5f907a9` | BSD-3-Clause (UFACTORY) |
| `assets/xarm7_dex3-1/mjcf/assets/dex3_1` (Unitree Dex3-1 hand) | MuJoCo Menagerie `unitree_g1` | `370c43965323c0944b433b202aac5058b5f907a9` | BSD-3-Clause (Unitree) |
| `assets/h1_2_inspire/mjcf/assets/h1_2` (Unitree H1-2 with Inspire hands) | [unitreerobotics/unitree_ros](https://github.com/unitreerobotics/unitree_ros) `robots/h1_2_description` | `157ff950351e5f535e03c5d85a16b7d594b3dbcc` | BSD-3-Clause (Unitree) |
| `assets/tidybot_leaphand*/mjcf/assets/tidybot` (TidyBot base) | MuJoCo Menagerie `stanford_tidybot` | `eea4c7431b63da8278b0ff31638e0b0e941cec0e` | MIT (Stanford IPRL) |
| `assets/tidybot_leaphand*/mjcf/assets/gen3` (Kinova Gen3) | MuJoCo Menagerie `stanford_tidybot` (from `kinova_gen3`) | `eea4c7431b63da8278b0ff31638e0b0e941cec0e` | BSD-3-Clause (Kinova) |
| `assets/tidybot_leaphand*/mjcf/assets/leaphand` | copies of the LEAP Hand meshes in `assets/ur7e_leaphand` | — | as `assets/ur7e_leaphand` |
| `assets/ur7e_xhand/mjcf/assets/xhand_pub`, `assets/ur7e_xhand/mjcf/xhand_published.xml` (published XHand1 model, converted from glTF) | [fiveages-sim/robot-descriptions-common](https://github.com/fiveages-sim/robot-descriptions-common) `dexhands/xhand1_description/meshes` | — | Apache-2.0 |
| `assets/ur7e_xhand/mjcf/assets/xhand_back` (the XHand's finger meshes split into body and back cover) | derived from `assets/ur7e_xhand`'s hand meshes and the published model above | — | as its sources |
| `assets/ur7e_xhand/sim_appearance/ur7e_parts` (UR7e visual meshes split by material) | [UniversalRobots/Universal_Robots_ROS2_Description](https://github.com/UniversalRobots/Universal_Robots_ROS2_Description) `meshes/ur5e/visual` (the UR7e's visual meshes, `config/ur7e/visual_parameters.yaml`) | `c7a638ecac5a0e8ff970de67785b9ea472356874` | BSD-3-Clause (UR's Graphical Documentation terms cover other models' meshes, not these) |
| `assets/ur7e_xhand/sim_appearance/xhand1_v1.3` (right hand of the official XHAND1 URDF package, v1.3) | the manufacturer's `XHAND1_URDF_ver 1.3` package | — | **not specified**: no license accompanies the package. Included for noncommercial research reproducibility; contact the manufacturer for other uses. |

## Datasets

- **DROID** (https://droid-dataset.github.io/) and its post-release annotations
  (https://huggingface.co/KarlP/droid) are governed by their own licenses. SPACES
  does not redistribute DROID; see [`docs/pipeline.md`](docs/pipeline.md) (Step 0) for download instructions.

## Key Python dependencies

SPACES installs standard open-source Python packages (PyTorch, NumPy, SciPy,
OpenCV, Trimesh, MuJoCo, pytorch_kinematics, torchsdf, PyTorch3D, CMA-ES, etc.),
each under its own license (predominantly BSD/MIT/Apache-2.0). The LeRobot v2.1 export targets the
[LeRobot](https://github.com/huggingface/lerobot) dataset format, under its own license.
