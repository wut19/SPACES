# Pipeline

## Overview

A DROID demonstration (fixed `ext1`/`ext2` third-person cameras + a gripper
`wrist` camera) is augmented in the following steps:

**End-to-end pipeline:**
1. Convert DROID → CEI episode
2. Segment the robot (SAM 3 masks)
3. Inpaint the robot out (ProPainter background)
4. Fit the camera extrinsics
5. Retarget the motion onto the target robot
6. Render the target robot and composite it over the inpainted scene
7. Filter the deliverables
8. *(Optional)* Export to a LeRobot v2.1 dataset

Steps 2/3/4 are computed **once per episode** and shared across targets; only
retarget (5) and render (6) multiply per target.

```
 raw DROID ─► 1. convert ─► CEI episode (ext1/ext2/wrist1.mp4 + <ep>.json)
                               │
     ┌──────────────┬──────────┴───────────┬──────────────┐
     ▼              ▼                       ▼              ▼
 2. SAM3 mask   4. fit camera        5. retarget      (source qpos)
 3. inpaint     (per-cam pose)       (→ target qpos)
     └──────────────┴──────────┬───────────┘
                               ▼
             6. render + composite ─► target robot in the real scene
```

## Quick start — one command

`spaces.pipeline.stream` runs steps 1–6 for you and is **idempotent** (re-running
resumes where it stopped). Preview first with `--dry_run`:

```bash
python -m spaces.pipeline.stream --dry_run \
    --input_dir data/droid --target fr3v2_leaphand --cameras ext1 ext2
```

You should see the per-stage work remaining:

```text
[prep] 1 episode(s) EXCLUDED as too long for SAM3/ProPainter (--max_episode_frames 4000); 1008 continue
[stream] GPU scheduler: 1 GPU(s) [0] x 1 job(s)/GPU = capacity 1
[stream] order: stage (STAGE-MAJOR — each stage finishes the WHOLE dataset before the next)
           phase 1 droid2cei      998 to do / 1008 total
           phase 2 sam3          2008 to do / 2016 total
           phase 3 propainter    2009 to do / 2016 total
           phase 4 extrinsic     2015 to do / 2016 total
           phase 5 align        10070 to do / 10080 total
           phase 6 render       20158 to do / 20160 total
```

Drop `--dry_run` to run it; add `--targets a b c` for several robots at once
(only the default `--order stage` renders more than one target), and
`--gpus 0 1 2 3 --jobs_per_gpu 2` to scale. A live dashboard is served at
`http://localhost:8100/` (add `--no-dashboard` for a non-interactive run).

On several nodes, run the same command on each node over a shared filesystem. Each node
takes every N-th episode; the node count and rank come from `--num_nodes` and
`--node_rank`, from `SPACES_NUM_NODES` and `SPACES_NODE_RANK`, or from Slurm or OpenMPI.

**Execution order** (`--order`): `stage` *(default — stage-major; the only mode
that takes several `--targets`)*, `stream` *(per-episode chains, all stages
overlap — fastest end-to-end; one target at a time, e.g. `--target fr3v2_xhand
--targets fr3v2_xhand`)*, or `wave` *(prepare every episode, then render every
episode)*. All three are idempotent and produce identical outputs.

The **Step-by-step** section below runs the same stages individually, which is
how you tune/debug one episode.

## Step-by-step

All stages run in the `SPACES` env. Each `python -m spaces.<...>` tool takes `--help`
and reads defaults from [`configs/spaces.yaml`](../configs/spaces.yaml) (CLI flags win).

### Step 0 — Get DROID data

```bash
python scripts/download_droid_subset.py --root data/droid --num_episodes 100
```

```text
data/droid/<episode>/<episode>/
├── trajectory.h5
├── recordings/            # MP4 / SVO camera videos
└── metadata_<id>.json
```

### Step 1 — Convert DROID → CEI

Aligns the three cameras to the wrist clock, re-encodes to 640×480, writes joints
and `qpos`.

```bash
conda activate SPACES
python -m spaces.dataset.droid2cei --input_dir data/droid --output_dir data/droid_cei \
    --overwrite --continue_on_error
```

```text
data/droid_cei/<episode>/<inner>/
├── <inner>.json          # format: cei_droid_episode; per-frame joint_positions(7), gripper_position, qpos(8)
├── ext1.mp4  ext2.mp4    # the two fixed third-person views
└── wrist1.mp4
```

### Step 2 — Segment the robot (SAM 3)

```bash
python -m spaces.masking.obtain_mask --input_dir data/droid_cei \
    --output_dir data/droid_cei_intermediate --cameras ext1 ext2 \
    --prompts "robotic arm" --skip_existing --continue_on_error
```

```text
data/droid_cei_intermediate/<episode>/<inner>/masks/<cam>/masks/*.png
```

**Tip:** if the arm drops out on some frames, raise `--sam3_prompt_frames` (re-detect
the prompt at N evenly-spaced frames) or lower `--sam3_det_thresh`.

### Step 3 — Inpaint the robot out (ProPainter)

```bash
python -m spaces.inpainting.inpainting --input_dir data/droid_cei \
    --mask_root data/droid_cei_intermediate --output_dir data/droid_cei_intermediate \
    --cameras ext1 ext2 --mask_dilation 8 --fp16 --skip_existing --continue_on_error
```

```text
data/droid_cei_intermediate/<episode>/<inner>/inpainted/<cam>/…/inpaint_out.mp4
```

### Step 4 — Fit the camera

Refines DROID's stored pose by maximizing silhouette IoU against the SAM 3 masks;
inspect `overlay.mp4` to confirm the fit.

```bash
EP=data/droid_cei/<episode>/<inner>/<inner>.json
python -m spaces.fitting.fit_cei --episode_json "$EP" \
    --mask_root data/droid_cei_intermediate --camera ext1
```

```text
data/droid_cei/<cam>_ext_param/        # a shared per-camera pose, reused across the dataset
├── extrinsic.json
├── extrinsic.overlay.mp4   # fitted robot silhouette over the real frames (sanity check)
└── extrinsic_warmstart/
```

**Tip:** for a hard rig use `--warm_start gui` for an interactive PnP picker.

### Step 5 — Retarget the motion onto the target robot

CEM + SGD over differentiable kinematics, matching the source and target contact
points.

```bash
python -m spaces.cei.align_dataset --in_root data/droid_cei \
    --source franka_robotiq --target fr3v2_leaphand
```

```text
data/droid_cei_intermediate/<episode>/<inner>/aligned/<target>/<inner>.json
```

### Step 6 — Render & composite the target robot

The showcase stage: drives the target's RoboGS Gaussians with a MuJoCo-FK
trajectory, renders through the fitted camera, and composites over the inpainted
background (photometrically matched to the real robot it replaces).

```bash
python -m spaces.rendering.render_cei_episode --episode_json "$EP" \
    --target fr3v2_leaphand --cameras ext1 ext2 \
    --aligned_root data/droid_cei_intermediate \
    --extrinsic_root data/droid_cei \
    --render_root data/droid_cei_intermediate --export_video --composite
```

Verified run (one camera, 316 frames, RTX 4090):

```text
[render_embodiment] case=fr3v2_leaphand robogs_root=.../thirdparty/robogs
[relight] ref=robot fit=meanstd … gain(BGR)=[1.006 1.006 1.006] offset=[-41.2 …]
[composite] output: …/composite_over_inpainted.mp4  fps=30  frames=316
[render_cei_episode] timing: raster=42.0s export=0.4s composite=5.0s total=47.3s (6.7 fps)
```

```text
data/droid_cei_intermediate/<episode>/<inner>/renders/<target>_<cam>/
└── composite_over_inpainted.mp4      # the target robot in the real scene (open this to inspect)
```

**Tip:** disable the photometric match with `--no_relight`; both cameras render in
one pass.

### Step 7 — Filter the deliverables

Scores every rendered deliverable (low-IoU fits, bad grasps, truncated clips, …)
and writes a report that the exporter reads.

```bash
python scripts/filter_final_data.py --final_root data/droid_cei_final
```

```text
data/droid_cei_final/
├── _filter_report.json   # per (episode, target, camera): measurements + any reasons
├── _filter_keep.txt  _filter_flagged.txt
└── <target>/<episode>/<inner>/{<inner>.json, ext1.mp4, ext2.mp4}   # composite deliverables
```

### Step 8 *(optional)* — Export to a LeRobot v2.1 dataset

One dataset per target embodiment; the mp4s are hardlinked (keep the output on the
same filesystem).

```bash
python scripts/cei_to_lerobot.py --final_root data/droid_cei_final \
    --out_root data/lerobot --workers 16 --schema full --episode_unit camera
```

Verified export of a local deliverable:

```text
[cei_to_lerobot] <target>: 1 episode(s), 316 frame(s), 1 task(s)
wrote data/lerobot/<target>/ for 1 target(s)
```

```text
data/lerobot/<target>/
├── data/chunk-000/episode_000000.parquet
├── videos/chunk-000/exterior_image_1_left/episode_000000.mp4
└── meta/{info.json, episodes.jsonl, episodes_stats.jsonl, tasks.jsonl, cei_episodes.jsonl}
```

`meta/info.json` records (verified) `features: exterior_image_1_left, state(23),
actions(23), …`, `fps: 30`, and `cei: {schema: full, episode_unit: camera,
source: franka_robotiq, target: <target>, measured_fps: 14.125}`. Use
`--schema full` to keep the target robot's own `qpos` as state/actions (the point
of a cross-embodiment dataset), or `--schema droid` for DROID-style keys.

## Setting up a new robot

The 10 target robots listed in the [README](../README.md#supported-target-robots) work out
of the box. To add your own target embodiment:

1. **Register it** in `spaces.cei.embodiments` (arm/hand joints, gripper mapping,
   MJCF/URDF path).
2. **Add its MJCF** under `assets/<name>/mjcf/` (robot description + meshes).
3. **Author its contact/penetration points** with the web GUI, which the
   retargeter matches against:
   ```bash
   python -m spaces.cei.functional_calibration        # writes configs/cei/<name>/contact_points.json
   python -m spaces.cei.functional_visualizer         # inspect the mesh + functional representation
   ```
   See [`configs/cei/README.md`](../configs/cei/README.md).
4. **Provide its RoboGS Gaussians** at `assets/<name>/robogs/semantic_3dgs/` plus
   the render inputs `assets/<name>/data/config/<name>_semantics.json` and
   `assets/<name>/data/initial_poses/*.npy`.

`--target <name>` then works everywhere.

## Configuration

Every tool's defaults come from one YAML; CLI flags always win. Precedence:
CLI > the module's section > the `common` section > argparse default. Discovery:
`--config PATH` → `$SPACES_CONFIG` → `./spaces.yaml` → `configs/spaces.yaml`.
`spaces.pipeline.stream` exports the resolved config to every stage it spawns, so one
file governs a whole run; [`configs/spaces.full.yaml`](../configs/spaces.full.yaml) is the
exhaustive reference for all 14 CLIs.

```yaml
# configs/spaces.yaml (excerpt)
common:
  device: cuda
  source: franka_robotiq
  target: fr3v2_leaphand
  sam3_checkpoint: ~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt
pipeline.stream:
  cameras: [ext1, ext2]
```
