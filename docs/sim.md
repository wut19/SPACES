# Simulation test bed

`spaces.sim` runs SPACES end to end in MuJoCo. A scripted expert records demonstrations on a
source robot, the production SPACES stages convert them to a target robot, and a pi05 policy
trained on the result runs closed loop on the simulated target. The simulator knows the
ground truth, so each part can be checked on its own:

| what | checked against | where |
|------|-----------------|-------|
| SAM 3 masks and ProPainter backgrounds | the true robot masks and the scene without the robot | `_sim_qa.json` ([Sim 2](#sim-2--convert-to-a-target-robot)) |
| retargeted trajectories | their execution on the target robot, open loop | [Sim 3](#sim-3--replay-the-retargeted-trajectories) |
| the converted dataset | a policy trained on it, run closed loop on unseen layouts | [Sim 7](#sim-7--evaluate-a-policy) |
| what the converted data is worth | demonstrations recorded on the simulated target robot itself, which stand in for real-robot data | [Sim 4](#sim-4-optional--record-target-robot-demonstrations), [Sim 5](#sim-5--build-training-sets) |

```text
Sim 1  collect / collect_robot   scripted demonstrations on a source robot, with ground truth
   │                             -> data/sim_<source>_cei/
Sim 2  convert                   SAM 3 -> ProPainter -> QA -> extrinsics -> retargeting -> render
   │                             -> filter -> LeRobot export
   ├── Sim 3  eval --mode replay   each retargeted trajectory, run open loop on the target
Sim 4  record                    demonstrations recorded on the target robot (optional)
Sim 5  scripts/cei_to_lerobot.py one-task training sets and mixtures
Sim 6  openpi                    pi05 fine-tuning
Sim 7  eval --mode policy        closed-loop evaluation on unseen layouts
```

## Quick start without model weights

```bash
python -m spaces.sim.collect --out data/sim_quick_cei --episodes_per_task 1 --workers 3
python -m spaces.sim.convert --cei_root data/sim_quick_cei --target ur7e_xhand --masks gt --inpaint gt --gpu 0
python -m spaces.sim.eval --mode replay --final_root data/sim_quick_cei_final --target ur7e_xhand \
    --out data/sim_eval/quick_replay
```

This records one Franka demonstration per task, converts them to the UR7e-XHand with the
simulator's true masks and backgrounds in place of SAM 3 and ProPainter, and replays the three
retargeted trajectories: about 75 s on one RTX 4090. The composite of the first
episode is
`data/sim_quick_cei_intermediate/cube_in_bowl_0000000/cube_in_bowl_0000000/renders/ur7e_xhand_ext1/composite_over_inpainted.mp4`,
and `data/sim_eval/quick_replay/summary.json` holds the replay results. Keep this root separate
from real runs: `convert` skips finished work, so a later SAM 3 run into the same root would
keep the true masks of these episodes.

## Setup

* **Environment.** The `SPACES` env of [Installation](installation.md). MuJoCo renders with EGL
  (`MUJOCO_GL=egl`, the default); in a container, `NVIDIA_DRIVER_CAPABILITIES` must include
  `graphics`. Where EGL is not available but an X display is, `MUJOCO_GL=glfw` renders the
  same images.
* **Weights.** `convert` runs SAM 3 and ProPainter ([Model weights](installation.md#model-weights)). The
  target robot is drawn by MuJoCo, so no RoboGS Gaussians are needed.
* **Training and evaluation.** An [openpi](https://github.com/Physical-Intelligence/openpi)
  checkout for Sim 6, and `pip install msgpack` in the `SPACES` env for the policy client of
  Sim 7.
* **Hardware.** Every command below except openpi's (training and the policy server) was run
  on one RTX 4090 (24 GB). Collection, replay and recording step the physics on the CPU and
  render with OpenGL; masks, inpainting and retargeting run on the GPU. The configs of Sim 6
  fine-tune the whole model, for which openpi's README lists over 70 GB of GPU memory on one
  GPU.
* **Tests.** `python tests/test_sim.py` checks the test bed on the CPU, without a GPU or
  weights.

## Tasks, robots and scene

| task | prompt | objects | success |
|------|--------|---------|---------|
| `cube_in_bowl` | put the red cube in the blue bowl | red cube (4.5 cm), blue bowl (15 cm inside) | the cube in the bowl |
| `stack_cubes` | stack the red cube on the green cube | red cube (4.5 cm), green cube (5.5 cm) | the red cube on the green one, which is still on the table |
| `can_on_plate` | put the yellow can on the white plate | yellow can (5.6 cm wide, 10 cm tall), white plate (18 cm) | the can upright on the plate |

In every task the object must also be released (not touching the robot) and at rest (slower
than 5 cm/s). The checks read the simulator's state, never the images.

**Seeds.** An episode is named `<task>_<seed>` (seven digits) and is fully determined by its
task and seed, which fix the object layout, the start-pose noise and the expert's variation.
Collection seeds start at `--seed0 + 100000 × k` for task k (`cube_in_bowl` 0, `stack_cubes` 1,
`can_on_plate` 2), so seed s has the same layout on every robot. Evaluation layouts use seeds
from 5,000,000 on, far from any collection seed.

| robot | what it is | source demonstrations | joint state |
|-------|------------|-----------------------|-------------|
| `franka_robotiq` | Franka + Robotiq 2F-85, the DROID robot | `spaces.sim.collect` | 8: 7 arm joints + gripper opening |
| `ur7e_xhand` | UR7e + XHand | `spaces.sim.collect_robot --robot ur7e_xhand --layout cei` | 18: 6 arm + 12 hand |
| `xarm7_dex3-1` | UFACTORY xArm7 + Unitree Dex3-1 hand | `spaces.sim.collect_robot --robot xarm7_dex3-1 --layout cei` | 14: 7 arm + 7 hand |
| `h1_2_inspire` | Unitree H1-2 upper body on a stand + right Inspire hand | — | 13: 7 arm + 6 actuated hand |
| `tidybot_leaphand` | TidyBot base (parked) + Kinova Gen3 arm + LEAP Hand | — | 23: 7 arm + 16 hand |
| `tidybot_leaphand_mobile` | the same with a movable base | — | 26: base x, y, yaw + 7 + 16 |

Every robot can be a target. The two TidyBots work only in the table-less scene.

**Robot models.** `scripts/build_xarm7_dex3_1.py`, `scripts/build_h1_2_inspire.py` and
`scripts/build_tidybot_leaphand.py` (both TidyBot variants by default; `--variant parked` or
`mobile` for one) build the added robots' models from pinned upstream commits. Each robot's
`assets/<robot>/mjcf/PROVENANCE.md` lists the commit and the changes, and
[`THIRD_PARTY_NOTICES.md`](../THIRD_PARTY_NOTICES.md) the licences. The matching
`scripts/build_<robot>_configs.py` writes `configs/cei/<robot>/`. `scripts/h1_2_reach.py` and
`scripts/tidybot_reach.py` are the reach studies that chose the H1-2's mount and the TidyBot's
parking pose.

**Appearance.** The UR7e-XHand's look comes from `assets/ur7e_xhand/sim_appearance/` (built by
its `prepare_appearance.py` from Universal Robots' description and the XHAND1 package). The
same hook applies it to the target render in `convert` and to the evaluation scene. It changes
visual geoms only, so the physics is the same as without it (`tests/test_sim.py`).

**Scene.** The robot's base sits at the world origin, on a table whose top is at z = 0. The
world frame is CEI's root frame, so a camera's true extrinsic is its world pose. Two
world-fixed exterior cameras, `ext1` and `ext2`, record 640×480 video at 15 Hz; the Franka also
carries a wrist camera. Control runs at 15 Hz, and each joint-position target is interpolated
over 34 physics steps (510 Hz). `SPACES_SIM_SCENE=floor` removes the table: the objects stand
on the floor at the table's height, and nothing else moves. Set it for every command of a
floor-scene dataset. `collect` records the scene in every episode, and replay, recording and
evaluation refuse an episode from the other scene; `collect_robot` does not record it, so its
episodes count as table-scene episodes.

## Sim 1 — Collect demonstrations on a source robot

```bash
python -m spaces.sim.collect --out data/sim_franka_cei --episodes_per_task 200 --workers 8
python -m spaces.sim.collect_robot --robot ur7e_xhand --layout cei --out data/sim_ur7e_cei --episodes_per_task 200 --workers 8
python -m spaces.sim.collect_robot --robot xarm7_dex3-1 --layout cei --out data/sim_xarm7_cei --episodes_per_task 200 --workers 8
```

The expert plans minimum-jerk end-effector segments, follows them with damped least-squares
inverse kinematics at every control step, and grasps physically. On the hand robots, a grasp
frame sits between the thumb and finger pads, and a synergy maps the grip command to the
finger joints. Only successful demonstrations are kept. Every attempt is logged to the root's
`_sim_manifest.jsonl`, so a rerun resumes after the last seed tried, and a larger
`--episodes_per_task` adds the next seeds to the same root.

| option | default | meaning |
|--------|---------|---------|
| `--out` | required | the root to write, named `<name>_cei` (`convert` derives its other roots from the name) |
| `--episodes_per_task` | 200 | successful demonstrations to keep per task |
| `--tasks` | all three | a subset of the tasks |
| `--seed0` | 0 | first seed of each task's block |
| `--workers` | a quarter of the CPU cores, at most 8 | episodes run in parallel |
| `--home_noise` | 0.03 | standard deviation (rad) of the start-pose noise on the arm joints |
| `--max_attempts_factor` | 3.0 | give up on a task after this many attempts per wanted demonstration |
| `--no_gt` | off | `collect` only: skip the ground-truth masks and backgrounds |
| `--robot` | — | `collect_robot` only: `ur7e_xhand` or `xarm7_dex3-1` |
| `--layout cei` | off | `collect_robot` only: write a source root as `collect` does. Without it, the demonstrations are written as target-robot recordings (`<out>/<robot>/...`, the layout of [Sim 4](#sim-4-optional--record-target-robot-demonstrations)) |

Each episode JSON holds the task prompt (`task_instruction`), the simulation metadata (`sim`:
robot, task, seed, object layout) and, per frame, the measured joint state (`qpos`), the
gripper or hand closure (`gripper_position`, 0 open to 1 closed) and the commanded targets. The
Franka's `qpos` is its 7 arm joints and the gripper opening, as in DROID; a hand robot's is its
full joint vector, with the joint names in `qpos_joints`.

```text
data/sim_<source>_cei/
├── <task>_<seed>/<task>_<seed>/
│   ├── <task>_<seed>.json            # the episode (spaces.dataset.droid2cei's format + sim metadata)
│   ├── ext1.mp4  ext2.mp4            # the Franka's also wrist1.mp4
│   └── _gt/<cam>/                    # masks/*.png: the true robot mask per frame; background.mp4: the scene without the robot
├── ext1_ext_param/  ext2_ext_param/  # exact camera poses, in the camera fitter's format
├── _sim_manifest.jsonl               # every attempt: seed, success, failure reason
└── _extra/                           # collect_robot: successful attempts beyond --episodes_per_task
```

Verified run (one demonstration per task on each robot):

```text
[collect] ok   cube_in_bowl_0000000  frames= 164    9.2s  (1/1)
[collect] ok   stack_cubes_0100000  frames= 116    7.2s  (1/1)
[collect] ok   can_on_plate_0200000  frames= 147    7.4s  (1/1)
[collect_robot] {"robot": "ur7e_xhand", "rendered": true, "layout": "cei", "minutes": 0.1, "per_task": {"cube_in_bowl": {"tried": 2, "success": 2, "kept": 1, …
[collect_robot] {"robot": "xarm7_dex3-1", "rendered": true, "layout": "cei", "minutes": 0.1, "per_task": {"cube_in_bowl": {"tried": 2, "success": 2, "kept": 1, …
```

A demonstration takes 5 to 10 s per worker, rendering included.

## Sim 2 — Convert to a target robot

```bash
python -m spaces.sim.convert --cei_root data/sim_franka_cei --target ur7e_xhand --gpu 0
python -m spaces.sim.convert --cei_root data/sim_xarm7_cei --source xarm7_dex3-1 --target ur7e_xhand \
    --sam3_prompt "white robot arm" --gpu 0
python -m spaces.sim.convert --cei_root data/sim_ur7e_cei --source ur7e_xhand --target franka_robotiq --gpu 0
```

`--source` names the robot that recorded the demonstrations (default `franka_robotiq`).
Retargeting reads a hand robot's joints by name, and its measured closure drives the same grip
modulation as the Robotiq's opening. The production stages run in this order, and each skips
work that is already done:

| stage | what it does | output (under `data/sim_<source>_cei_intermediate/<ep>/<ep>/` unless noted) |
|-------|--------------|------------------------------------------------|
| `masks` | SAM 3 masks of the source robot (`--masks gt`: the true masks) | `masks/<cam>/masks/*.png` |
| `inpaint` | ProPainter removes the source robot (`--inpaint gt`: the true background) | `inpainted/<cam>/<cam>/inpaint_out.mp4` |
| `qa` | scores the masks and backgrounds against the ground truth | `data/sim_<source>_cei_intermediate/_sim_qa.json` |
| `extrinsic` | copies the exact camera poses | `extrinsic/<cam>/extrinsic.json` |
| `align` | retargets each demonstration (`spaces.cei.align_dataset`, `--source` to `--target`) | `aligned/<target>/<ep>.json`, `<ep>.qpos.npy` |
| `render` | MuJoCo render of the target robot, composited over the background | `renders/<target>_<cam>/composite_over_inpainted.mp4` |
| `finalize` | the deliverable tree | `data/sim_<source>_cei_final/<target>/<ep>/<ep>/` |
| `filter` | the production deliverable filter (`scripts/filter_final_data.py`) | `data/sim_<source>_cei_final/_filter_report.json`, `_filter_keep.txt` |
| `export` | LeRobot v2.1 export (`scripts/cei_to_lerobot.py`) | `data/lerobot_sim_<source>/<target>/` |

| option | default | meaning |
|--------|---------|---------|
| `--cei_root` | required | the collected root, `<name>_cei` |
| `--source`, `--target` | `franka_robotiq`, `ur7e_xhand` | the recording robot and the robot to convert to |
| `--stages` | all, in order | run a subset, e.g. `--stages align` |
| `--masks gt`, `--inpaint gt` | SAM 3, ProPainter | use the simulator's truth instead |
| `--sam3_checkpoint` | `$SPACES_SAM3_CHECKPOINT`, else `~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt` | SAM 3 weights |
| `--sam3_prompt` | "robotic arm" | SAM 3 text prompt(s); with several, the mask is their union |
| `--sam3_prompt_frames` | 2 | frames SAM 3 is prompted at, evenly spaced (production: 3) |
| `--propainter_dir` | `thirdparty/ProPainter` | ProPainter checkout holding `weights/` |
| `--functional_offset` | 0.01 | metres the source contact points move into the grasp during retargeting (production: 0) |
| `--align_arg=<flag>`, `--filter_arg=<flag>` | none | one extra flag for the retargeter or the filter, repeatable |
| `--gpu`, `--align_workers`, `--render_workers` | 0, 2, 4 | GPU id; retargeting and render jobs run at once |
| `--workers` | 8 | CPU workers of the QA, filter and export stages |
| `--export_cameras`, `--export_include`, `--lerobot_root` | `ext1 ext2`, all, `data/lerobot_<name>` | the views, the episodes (a regex) and the root of the LeRobot export |
| `--no_filter` | off | export every deliverable without a filter report |
| `--limit N` | all | the first N episodes |
| `--num_shards N --shard k` | 1, 0 | every N-th episode from the k-th, to spread the per-episode stages over GPUs |

* **Mask QA.** `_sim_qa.json` holds one entry per episode and camera and a summary:
  `mask_iou_mean` (the mean IoU of the SAM 3 masks against the true ones), `mask_iou_worst_view`
  (the lowest IoU of any frame), `views_with_foreign_object_masked` (views where, in over a
  fifth of the frames, SAM 3 also masked something away from the robot, often the held
  object) and `inpaint_rmse_in_robot_region` (the inpainted background against the true one
  inside the robot's region, on a 0 to 255 scale). The simulation experiments' sets reached a
  mean IoU of 0.95 to 0.98 (0.976 from the Franka, 0.975 from the UR7e-XHand, 0.970 from the
  xArm7-Dex3-1, and 0.954 from the Franka in the table-less scene). Look at the masks before training when a run falls far below;
  `--masks gt --inpaint gt` gives the ideal masks and backgrounds.
* **Filter.** `scripts/filter_final_data.py` measures every deliverable and lists the bad ones;
  it deletes nothing. It flags unreadable or truncated videos, a target hand that sits away
  from the source gripper at the grasp (`extrinsic_grasp_offset`) or does not cover the
  gripper's place at the grasp (`grasp_no_contact`), camera fits that miss the robot, and an
  arm pointing up while it moves down. `_filter_keep.txt` lists the kept views, one per line:
  dataset, target, episode, inner folder, camera and `-`, separated by tabs.
* **Export.** One LeRobot v2.1 dataset per target robot, with one episode per camera view
  (`--export_cameras`), at 15 fps: `exterior_image_1_left` (480×640 video), `state` and
  `actions` (the target robot's joints, absolute) and the task prompt. In converted data,
  `actions` is the next frame's joint state of the retargeted trajectory; in target-robot
  recordings ([Sim 4](#sim-4-optional--record-target-robot-demonstrations)) it is the target
  the robot was commanded. `meta/cei_episodes.jsonl` maps every LeRobot episode back to its
  root, episode and camera.
* **Sources.** SAM 3's default prompt misses the xArm7's white base column, and ProPainter then
  leaves it standing; `--sam3_prompt "white robot arm"` masks the whole robot (mask IoU 0.97
  against the ground truth, against 0.82 in `ext1` with the default). Between the xArm7-Dex3-1 and the
  UR7e-XHand, retargeting follows the finger correspondence in
  [`configs/cei/pairs/`](../configs/cei/pairs/) (thumb to thumb), which also fixes the hand's roll
  at the first frame. Converted to the Franka, the Robotiq's linkage is put back on its closing
  motion, and the deliverables carry the 8-value state.
* **Several targets.** A root converted to a second target reuses its masks and backgrounds;
  aligned trajectories, renders, deliverables and LeRobot datasets are kept per target.
* **Differences from production.** The extrinsics are the simulator's exact camera poses, not
  a fit. MuJoCo draws the target robot instead of RoboGS, since the policy later drives a
  MuJoCo robot, and relighting is off because source and target share the renderer.
  Retargeting moves the source contact points 1 cm into the grasp and groups the UR7e-XHand's
  thumb against its four fingers (`configs/cei/ur7e_xhand/contact_groups.sim.json`), so the
  hand closes onto the object; production retargeting uses neither. SAM 3 is prompted at 2
  frames instead of 3: with 3, the middle prompt falls while the gripper holds the object, and
  SAM 3 then tracks the object as part of the robot.

Verified run (Franka to UR7e-XHand, 3 episodes, SAM 3 and ProPainter, 7 minutes on
one RTX 4090):

```text
[convert] qa: {"views": 6, "mask_iou_mean": 0.9742, "mask_iou_worst_view": 0.9583, "views_with_foreign_object_masked": 0, "inpaint_rmse_in_robot_region": 7.19}
[convert] finalize: 3 episode(s) delivered to …/data/sim_franka_cei_final/ur7e_xhand
[cei_to_lerobot] ur7e_xhand: 6 episode(s), 854 frame(s), 3 task(s)
```

SAM 3 and ProPainter take most of that, about a minute each per episode. To use several GPUs,
run the per-episode stages once per shard and the rest once:

```bash
python -m spaces.sim.convert --cei_root data/sim_franka_cei --target ur7e_xhand \
    --stages masks inpaint extrinsic align render --num_shards 2 --shard 0 --gpu 0 &
python -m spaces.sim.convert --cei_root data/sim_franka_cei --target ur7e_xhand \
    --stages masks inpaint extrinsic align render --num_shards 2 --shard 1 --gpu 1 &
wait
python -m spaces.sim.convert --cei_root data/sim_franka_cei --target ur7e_xhand --stages qa finalize filter export
```

## Sim 3 — Replay the retargeted trajectories

```bash
python -m spaces.sim.eval --mode replay --final_root data/sim_franka_cei_final --target ur7e_xhand \
    --out data/sim_eval/franka_to_ur7e_replay
```

Each retargeted trajectory runs open loop on the target, from its source episode's layout, and
the task is scored after the robot holds the last target for `--hold_s` (1 s). The success
rate shows whether the converted data is executable on the target, and so bounds what a policy
trained on it can reach. For another pair, pass that conversion's final root and target.

* `summary.json`: per task, `episodes`, `success`, `rate` and `errors`, and the totals.
* `episodes.jsonl`: one line per episode with the task's check (`success_info`), the first
  successful step, how high the object was lifted (`max_lift_mm`) and the mean joint tracking
  error of arm and hand (`track_err_arm_rad`, `track_err_hand_rad`).
* `videos/`: the first `--videos` (3) replays per task. `--hd_size 1920x1440 --hd_keep 0` also
  films every clean success at that size.

`--workers` (8) runs episodes in parallel; `--tasks`, `--limit N` and `--episodes <name> ...`
select episodes. Three replays take a few seconds.

## Sim 4 *(optional)* — Record target-robot demonstrations

The counterpart of data recorded on the real target robot. Further demonstrations from the
same source robot are retargeted, replayed on the target, and recorded from the target's own
render when the replay succeeds, with the measured joint state and the commanded targets as
actions.

```bash
python -m spaces.sim.collect --out data/sim_franka_real_cei --seed0 1000 --episodes_per_task 300 --workers 8
python -m spaces.sim.convert --cei_root data/sim_franka_real_cei --target ur7e_xhand --stages align --gpu 0
python -m spaces.sim.record --cei_root data/sim_franka_real_cei --out data/sim_franka_real_cei_final \
    --target ur7e_xhand --per_task 200 --skip_first 0
```

From a hand robot, collect with `collect_robot --layout cei` and add `--source` to the `align`
step:

```bash
python -m spaces.sim.collect_robot --robot ur7e_xhand --layout cei --out data/sim_ur7e_real_cei \
    --seed0 1000 --episodes_per_task 600 --workers 8
python -m spaces.sim.convert --cei_root data/sim_ur7e_real_cei --source ur7e_xhand --target franka_robotiq \
    --stages align --gpu 0
python -m spaces.sim.record --cei_root data/sim_ur7e_real_cei --out data/sim_ur7e_real_cei_final \
    --target franka_robotiq --per_task 200 --skip_first 0
```

`--seed0 1000` keeps these demonstrations apart from the converted set. Only the `align` stage
is needed, since `record` renders the target itself.

| option | default | meaning |
|--------|---------|---------|
| `--per_task` | 200 | successful recordings to keep per task, in seed order |
| `--skip_first` | 200 | per task, leave out the first N demonstrations (for recording from the converted set's own root); 0 for a separate root |
| `--camera` | `ext1` | the one camera recorded |
| `--hold_s`, `--workers` | 1.0, 8 | as in replay |

`record` writes `<out>/<target>/<ep>/<ep>/{<ep>.json, <camera>.mp4}`, keeps
successes beyond `--per_task` in `_extra/`, and reports per task in `_record_summary.json`. When
a task has fewer successes it exits with status 2 (`SHORT of 200/task`); collect and align more
demonstrations into the same root, then rerun it; finished replays are not repeated. The
simulation experiments replayed 200 to 600 demonstrations per task to keep 200 recordings.

## Sim 5 — Build training sets

The simulation experiments train one model per task on the `ext1` views, from three kinds of
sets: target-robot recordings only (N = 20, 25, 50, 100 or 200), mixtures of N recordings and
200 − N converted episodes (N = 20, 25, 50 or 100), and the converted set alone (the filter's
kept `ext1` views of the 200 demonstrations).

A converted set of one task, filtered (the export reads `_filter_report.json`):

```bash
python scripts/cei_to_lerobot.py --final_root data/sim_franka_cei_final --out_root data/lerobot_sim_spaces_cube \
    --schema full --episode_unit camera --targets ur7e_xhand --cameras ext1 --include '^cube_in_bowl_'
```

Target-robot recordings of one task (they carry no filter report):

```bash
python scripts/cei_to_lerobot.py --final_root data/sim_franka_real_cei_final --out_root data/lerobot_sim_real_cube \
    --schema full --episode_unit camera --targets ur7e_xhand --cameras ext1 --include '^cube_in_bowl_' --no_filter
```

A mixture is a list of episode names exported from both roots. The converted episodes come
from the filter's keep list, so the filter is not applied again. This writes the lists of one
task for every N:

```python
from pathlib import Path

target, task = "ur7e_xhand", "cube_in_bowl"
real = sorted(p.name for p in Path(f"data/sim_franka_real_cei_final/{target}").glob(f"{task}_*"))
rows = [line.split("\t") for line in Path("data/sim_franka_cei_final/_filter_keep.txt").read_text().splitlines()]
cei = sorted({r[2] for r in rows if r[1] == target and r[4] == "ext1" and r[2].startswith(task + "_")})
Path("lists").mkdir(exist_ok=True)
for n in (20, 25, 50, 100, 200):
    Path(f"lists/real{n}_{task}.txt").write_text("\n".join(real[:n]) + "\n")
    if n < 200:
        Path(f"lists/mix{n}_{task}.txt").write_text("\n".join(real[:n] + cei[: 200 - n]) + "\n")
```

```bash
for list in lists/*_cube_in_bowl.txt; do
  python scripts/cei_to_lerobot.py --final_root data/sim_franka_real_cei_final data/sim_franka_cei_final \
      --out_root data/lerobot_sim_$(basename $list .txt) --schema full --episode_unit camera \
      --targets ur7e_xhand --cameras ext1 --no_filter --episodes_file $list
done
```

The first N recordings and the first 200 − N kept episodes are taken in seed order. A list
longer than what exists is cut short, so check the episode count the export prints.

## Sim 6 — Train pi05

[`configs/openpi/spaces_sim_configs.py`](../configs/openpi/spaces_sim_configs.py) defines one
config per target robot:

| target | config | joint state |
|--------|--------|-------------|
| `ur7e_xhand` | `spaces_pi05_simpp_ur7e_xhand_absq` | 18 |
| `franka_robotiq` | `spaces_pi05_simpp_franka_robotiq_absq` | 8 |
| `xarm7_dex3-1` | `spaces_pi05_simpp_xarm7_dex3_1_absq` | 14 |
| `h1_2_inspire` | `spaces_pi05_simpp_h1_2_inspire_absq` | 13 |
| `tidybot_leaphand` | `spaces_pi05_simpp_tidybot_leaphand_absq` | 23 |
| `tidybot_leaphand_mobile` | `spaces_pi05_simpp_tidybot_leaphand_mobile_absq` | 26 |

All six use the recipe of the simulation experiments:

| setting | value |
|---------|-------|
| model | pi05 from `pi05_base`, 16-step action chunks |
| inputs | the `ext1` image (the two wrist slots masked off), the joint state, the prompt |
| actions | absolute joint targets, normalised by the training set's quantiles (no delta actions) |
| optimiser | AdamW, gradient norm clipped at 1.0, no EMA |
| learning rate | 2e-5 after a 500-step warmup, cosine decay to 1e-6 |
| length | 20,000 steps at batch 32 |

Copy the file into an [openpi](https://github.com/Physical-Intelligence/openpi) checkout (the
simulation experiments used commit `215abfb`) and add it to openpi's config list:

```bash
OPENPI=/path/to/openpi
cp configs/openpi/spaces_sim_configs.py $OPENPI/src/openpi/training/
python - $OPENPI/src/openpi/training/config.py <<'PY'
import sys

p = sys.argv[1]
s = open(p).read()
anchor = "_CONFIGS_DICT = {config.name: config for config in _CONFIGS}"
assert anchor in s, "openpi's config registry moved; register the configs by hand"
add = ("from openpi.training import spaces_sim_configs as _spaces_sim_configs  # noqa: E402\n"
       "_CONFIGS = [*_CONFIGS, *_spaces_sim_configs.get_configs()]\n\n")
if "spaces_sim_configs" not in s:
    open(p, "w").write(s.replace(anchor, add + anchor, 1))
PY
```

Each config's `repo_id` is the robot's name, so `HF_LEROBOT_HOME` is the export root:

```bash
cd $OPENPI
export HF_LEROBOT_HOME=<SPACES>/data/lerobot_sim_mix20_cube_in_bowl
uv run scripts/compute_norm_stats.py --config-name spaces_pi05_simpp_ur7e_xhand_absq
XLA_PYTHON_CLIENT_MEM_FRACTION=0.9 uv run scripts/train.py spaces_pi05_simpp_ur7e_xhand_absq \
    --exp-name=sim_mix20_cube --overwrite
```

* openpi writes the statistics to `assets/<config>/<robot>/` in its checkout, a path that every
  dataset trained with one config shares, so compute them again before each training.
* Checkpoints land in `checkpoints/<config>/<exp-name>/<step>/` in the openpi checkout.
* `SPACES_PI05_BASE_PARAMS` overrides the base weights (default
  `gs://openpi-assets/checkpoints/pi05_base/params`).
* The experiments trained with openpi's PyTorch trainer on 4 GPUs (`torchrun --standalone
  --nnodes=1 --nproc_per_node=4 scripts/train_pytorch.py <config> --exp_name <name>
  --pytorch_training_precision float32`). It loads base weights converted with openpi's
  `examples/convert_jax_model_to_pytorch.py`, named by `SPACES_PI05_PYTORCH_WEIGHTS`.

## Sim 7 — Evaluate a policy

Serve a checkpoint with openpi's policy server, in the openpi checkout:

```bash
uv run scripts/serve_policy.py policy:checkpoint --policy.config=spaces_pi05_simpp_ur7e_xhand_absq \
    --policy.dir=checkpoints/spaces_pi05_simpp_ur7e_xhand_absq/sim_mix20_cube/<step>
```

Then run the evaluation against it from the `SPACES` env, once per evaluation seed, and
average the results:

```bash
for s in 0 1 2; do
  python -m spaces.sim.eval --mode policy --final_root data/sim_franka_cei_final --target ur7e_xhand \
      --policy ws://localhost:8000 --tasks cube_in_bowl --camera ext1 --episodes_per_task 50 --seed $s \
      --out data/sim_eval/mix20_cube_seed$s
done
python - <<'PY'
import json, statistics

rates = [100 * json.load(open(f"data/sim_eval/mix20_cube_seed{s}/summary.json"))["rate"] for s in (0, 1, 2)]
print(f"success {statistics.mean(rates):.1f} ± {statistics.stdev(rates):.1f} % over seeds 0, 1, 2")
PY
```

The policy sees the `ext1` image, the joint state and the prompt, and returns a chunk of
absolute joint targets; the first `--replan` of them run before the next query. An episode
ends at the first step the task's check passes, or after `--max_seconds`.

| option | default | meaning |
|--------|---------|---------|
| `--final_root` | required | the start poses (first frames of its episodes) and the joint order; give every model you compare the same root |
| `--policy` | required | `ws://HOST:PORT` (openpi's policy server), or `openpi:<config>:<checkpoint dir>` to load it in process where openpi can be imported |
| `--target`, `--tasks`, `--camera` | `ur7e_xhand`, all three, `ext1` | what is evaluated |
| `--episodes_per_task` | 50 | layouts per task, all unseen |
| `--seed` | 0 | seed s evaluates layouts and start poses s·E to s·E + E − 1 (E = `--episodes_per_task`) and seeds the policy's sampling |
| `--replan`, `--max_seconds` | 8, 30 | actions run per query; time limit per episode |
| `--videos` | 3 | episodes per task saved to `videos/` |
| `--confirm_s` | 0 | hold still this long after a success and check the task again (`held_success`, `held_clean`) |
| `--hd_size`, `--hd_cameras`, `--hd_keep` | off, `--camera`, 3 | films of successful episodes at a larger size |

`summary.json` holds the success counts and rates per task and in total. `episodes.jsonl` adds,
per episode, the step of the first success, the number of policy queries and their mean time
(`infer_ms`), the task's final check (`final_info`) and a `track` of the object: the steps at
which the robot first touched and lifted it, how high it was lifted, how far it was pushed
before the lift, how often it dropped to the table, and its final distance to the target.

## Other targets

* **H1-2**, with the settings of the simulation experiments:
  ```bash
  python -m spaces.sim.convert --cei_root data/sim_franka_cei --target h1_2_inspire --gpu 0 \
      --align_arg=--per_frame_epochs=100 --align_arg=--downsample_ratio=1 --filter_arg=--min_grasp_cover=0.10
  ```
  The retargeter's default of 30 steps on every third frame lets the hand lag the Franka during
  fast approaches, hence 100 steps on every frame. A declared grasp frame
  (`configs/cei/h1_2_inspire/ee_frame.json`) gives the palm-down pinch the H1-2 can reach, and
  after retargeting the coupled finger joints are put back on the hand's transmission. The
  deliverables carry the 13 driven joints.
* **TidyBot**, in the table-less scene. Set `SPACES_SIM_SCENE=floor` for every command of the
  dataset:
  ```bash
  export SPACES_SIM_SCENE=floor
  python -m spaces.sim.collect --out data/sim_floor_cei --episodes_per_task 200 --workers 8
  python -m spaces.sim.convert --cei_root data/sim_floor_cei --target tidybot_leaphand_mobile --gpu 0
  ```
  The movable base's joints are declared as `base_joints` in
  `configs/cei/tidybot_leaphand_mobile/joint_config.json`. The retargeter optimises them with
  the arm, keeps them in range, penalises base motion between frames (`--base_weight`, 1) and
  pulls the arm toward its ready pose (`--posture_weight`, 0.05), so the base takes over the
  larger motions. `tidybot_leaphand` keeps the base parked.

## Reproducing the simulation experiments

* Converted sets: 200 source demonstrations per task, seeds from 0; their filtered ext1 views,
  one dataset and one model per task.
* Target-robot sets: 200 successful recordings per task of further demonstrations.
* Training sets per task: target-robot only with N = 20, 25, 50, 100, 200; mixtures of N
  target-robot and 200 - N converted episodes with N = 20, 25, 50, 100; converted only (the
  kept views).
* Training: the configs above (pi05 from pi05_base, 20k steps, batch 32). The results were
  trained with openpi's PyTorch trainer on 4 GPUs (`torchrun --standalone --nnodes=1
  --nproc_per_node=4 scripts/train_pytorch.py <config> --exp_name <name>
  --pytorch_training_precision float32`), with float32 weights and optimiser state and the
  forward pass under bfloat16 autocast, a local change to openpi's `train_pytorch.py`.
* Evaluation: the checkpoint at 20k steps, ext1, 50 layouts per task for each of the seeds
  0, 1 and 2, with the converted set's `--final_root` for every model of a transfer.
* Transfers: Franka to UR7e-XHand, Franka to H1-2, Franka to the movable TidyBot (floor
  scene; only the 200 target-robot and the 20 + 180 sets), xArm7-Dex3-1 to UR7e-XHand (SAM 3
  prompt "white robot arm"), UR7e-XHand to Franka and UR7e-XHand to xArm7-Dex3-1. The
  hand-robot sources come from `collect_robot --layout cei`.

## Tools

* `python -m spaces.sim.viewer --root data`, then http://127.0.0.1:8010/: a browser page per
  episode with the source videos (SAM 3 and true masks as overlays), the composites, the
  robot-only render, the background, the replay, the joint trajectories and the filter, QA and
  replay verdicts. `--root s3://bucket/prefix` reads through s3cmd. It only reads.
* `python -m spaces.sim.film_demos --cei_root data/sim_franka_cei --out data/sim_films --per_task 3`:
  high-resolution films of `collect`'s demonstrations, replayed exactly from their seeds.
* `python -m spaces.sim.lineup`: several robots in one table-less scene, each replaying its own
  demonstration or retargeted trajectory, filmed from two cameras (see its `--help`).
* `python -m spaces.sim.robot_preview --robot <robot> --poses poses.json --out <dir>`: a robot
  at given joint values in the scene, from `ext1`, `ext2` and a wide view, for checking a new
  robot.
* `python scripts/render_sim_dataset.py`: draws the robot of an existing RoboGS-rendered DROID
  dataset with MuJoCo instead, reusing its masks, backgrounds, extrinsics and trajectories.

## Environment variables

| variable | default | effect |
|----------|---------|--------|
| `SPACES_SIM_SCENE` | `table` | `floor`: the table-less scene |
| `SPACES_SAM3_CHECKPOINT` | `~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt` | `convert`'s default `--sam3_checkpoint` |
| `SPACES_SIM_APPEARANCE` | `assets/ur7e_xhand/sim_appearance/appearance.json` | the UR7e-XHand's materials and meshes |
| `SPACES_SIM_OBJ_FRICTION` | the tasks' own | the objects' MuJoCo friction, `"sliding torsional rolling"` |
| `SPACES_SIM_EGL_DEVICES` | unset | spread the render workers of collection, replay and recording over this many EGL devices |
| `SPACES_SIM_PALETTE` | `on` | `off`: render the MJCF's own materials for targets drawn with `render_sim`'s palette (`franka_robotiq`, and the robots of `render_sim_dataset.py`) |
| `SPACES_SIM_DARK_CELL` | `blue` | the colour of the UR texture's empty palette cell (`keep`, `linkgray`) |
| `SPACES_SIM_PUBLISHED_PARTS`, `SPACES_SIM_COVERS`, `SPACES_SIM_PUBLISHED_HAND` | `off`, `on`, `off` | the published XHand1 meshes in place of the repository's (validation aids) |
| `SPACES_SIM_STAGE` | `/tmp/spaces_sim` | `render_sim_dataset.py`'s staging directory |
| `SPACES_PI05_BASE_PARAMS`, `SPACES_PI05_PYTORCH_WEIGHTS` | openpi's `pi05_base`, unset | base weights of the training configs |

## Troubleshooting

| message or symptom | what to do |
|--------------------|------------|
| EGL errors when rendering, e.g. `EGLError` or `'GLContext' object has no attribute '_context'` | use `MUJOCO_GL=glfw` with an X display; in a container, add `graphics` to `NVIDIA_DRIVER_CAPABILITIES` |
| `FATAL: ... must be named <name>_cei` | name the collected root `<name>_cei`; `convert` derives `_cei_intermediate` and `_cei_final` from it |
| `FATAL: SAM 3 checkpoint not found at ...` | pass `--sam3_checkpoint`, or set `SPACES_SAM3_CHECKPOINT` |
| `FATAL: episode recorded in the 'floor' scene, this run uses 'table' (SPACES_SIM_SCENE)` | set `SPACES_SIM_SCENE` the same for every command of a dataset |
| `FATAL: the UR7e-XHand reference appearance is missing` | the checkout lacks `assets/ur7e_xhand/sim_appearance/`, or `SPACES_SIM_APPEARANCE` points elsewhere |
| a low `mask_iou_mean` or many `views_with_foreign_object_masked` in `_sim_qa.json` | look at the masks in the viewer, try another `--sam3_prompt`, or use `--masks gt --inpaint gt` |
| `record` exits with status 2 (`SHORT of 200/task`) | collect and align more demonstrations into the same root, then rerun `record` |
| `FATAL: ... demo(s) have no retargeted trajectory (run convert --stages align first)` | run `convert --stages align` on the root before `record` |
| `[convert] INCOMPLETE: {...} item(s) failed; rerun to retry them` | rerun the same command: finished work is skipped, and only the failed items run again; their errors are printed above that line |
