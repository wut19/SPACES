<!-- TODO: add a teaser figure, and fill in the Paper, Project Page and Dataset links. -->

<h1 align="center">SPACES</h1>

<h3 align="center">
A Scalable Pipeline for Generalizable Cross-Embodiment Data Synthesis
</h3>

<p align="center">
| <a href="#"><b>Paper</b></a> | <a href="https://spaces-robot.github.io/"><b>Project Page</b></a> | <a href="https://huggingface.co/datasets/Geoffrey19/xsyn"><b>Dataset</b></a> | <a href="docs/README.md"><b>Documentation</b></a> |
</p>

---

## About

SPACES turns demonstrations recorded on one robot into demonstrations of other robots. It removes
the recorded robot from the camera videos, retargets its motion onto a target robot, and renders
the target robot back into the original scene. Applied to [DROID](https://droid-dataset.github.io/),
it produces about 400k episodes (2.4k hours) for 10 target robots, as
[LeRobot](https://github.com/huggingface/lerobot) v2.1 datasets.

SPACES converts a demonstration with:

- [SAM 3](https://github.com/facebookresearch/sam3) masks of the recorded robot, and
  [ProPainter](https://github.com/sczhou/ProPainter) inpainting of the scene behind it
- Camera poses refined by maximizing the silhouette IoU against the masks
- Retargeting that matches contact points between the recorded and the target robot, with CEM and
  gradient descent through differentiable kinematics
- [Robo-GS](https://arxiv.org/abs/2408.14873) rendering of the target robot, composited over the
  inpainted scene, with its brightness matched to the robot it replaces
- A filter that flags bad camera fits, bad grasps and truncated videos before export

SPACES scales with:

- One resumable command that runs every stage from conversion to rendering, with a live dashboard
- Masks, inpainting and camera poses computed once per episode and shared by all target robots
- Scheduling over several GPUs and several nodes

SPACES evaluates its data with:

- A [MuJoCo test bed](docs/sim.md) that runs the same stages on scripted demonstrations, scores
  the masks and backgrounds against the simulator's ground truth, and replays the retargeted
  trajectories on the target robot
- pi05 training configs for [openpi](https://github.com/Physical-Intelligence/openpi), and
  closed-loop evaluation of the trained policies on unseen layouts

## Getting Started

Install SPACES in one conda environment, with all its dependencies (15 to 30 minutes; needs git,
conda and a CUDA toolkit):

```bash
git clone --recurse-submodules https://github.com/wut19/SPACES.git && cd SPACES
scripts/create_spaces_env.sh
conda activate SPACES
```

Then run SPACES end to end in simulation, without any model weights (about 75 s on one RTX 4090):

```bash
python -m spaces.sim.collect --out data/sim_quick_cei --episodes_per_task 1 --workers 3
python -m spaces.sim.convert --cei_root data/sim_quick_cei --target ur7e_xhand --masks gt --inpaint gt --gpu 0
python -m spaces.sim.eval --mode replay --final_root data/sim_quick_cei_final --target ur7e_xhand \
    --out data/sim_eval/quick_replay
```

Next:

- [Installation](docs/installation.md): the environment and the model weights
- [Pipeline](docs/pipeline.md): DROID to target robots, in one command or stage by stage
- [Simulation test bed](docs/sim.md): from scripted demonstrations to pi05 training and evaluation

## Supported Target Robots

SPACES renders these robots into DROID's scenes, in place of DROID's Franka with a Robotiq 2F-85:

| Arm | Hands |
| --- | --- |
| Franka FR3 (`fr3v2_<hand>`) | `leaphand`, `ruihand`, `xhand`, `inspirehand`, `wujihand` |
| UR7e (`ur7e_<hand>`) | `leaphand`, `ruihand`, `xhand`, `inspirehand`, `wujihand` |

Rendering a robot needs its Robo-GS Gaussians, which this repository does not include
([Model weights](docs/installation.md#model-weights)). `spaces.cei.embodiments` lists every
registered robot, and [Setting up a new robot](docs/pipeline.md#setting-up-a-new-robot) explains
how to add one.

## Supported Simulation Robots

| Robot | Arm and hand | Used as |
| --- | --- | --- |
| `franka_robotiq` | Franka with a Robotiq 2F-85 | source, target |
| `ur7e_xhand` | UR7e with an XHand | source, target |
| `xarm7_dex3-1` | UFACTORY xArm7 with a Unitree Dex3-1 hand | source, target |
| `h1_2_inspire` | Unitree H1-2 upper body with an Inspire hand | target |
| `tidybot_leaphand` | TidyBot base (parked) with a Kinova Gen3 arm and a LEAP Hand | target, in the table-less scene |
| `tidybot_leaphand_mobile` | the same, with a movable base | target, in the table-less scene |

## Supported Hardware

| Use | Hardware |
| --- | --- |
| Pipeline and simulation test bed | one CUDA GPU with at least 16 GB of memory (24 GB is comfortable); tested on an RTX 4090 |
| pi05 training with the simulation configs | more than 70 GB of GPU memory, openpi's figure for full fine-tuning on one GPU |

## Acknowledgment

SPACES is built upon [DROID](https://droid-dataset.github.io/),
[SAM 3](https://github.com/facebookresearch/sam3), [ProPainter](https://github.com/sczhou/ProPainter)
and [Robo-GS](https://arxiv.org/abs/2408.14873), and uses [MuJoCo](https://mujoco.org/),
[pytorch_kinematics](https://github.com/UM-ARM-Lab/pytorch_kinematics),
[gsplat](https://github.com/nerfstudio-project/gsplat), [LeRobot](https://github.com/huggingface/lerobot)
and [openpi](https://github.com/Physical-Intelligence/openpi).
