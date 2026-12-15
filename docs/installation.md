# Installation

## Environment

Unlike multi-environment augmentation pipelines, **SPACES runs every stage in a
single Conda environment** (`SPACES`).

```bash
# Clone with submodules (gsplat, fused-ssim, pycolmap, ProPainter are submodules)
git clone --recurse-submodules https://github.com/wut19/SPACES.git
cd SPACES
# if you already cloned without --recurse-submodules:
git submodule update --init --recursive

# One-shot env: torch 2.5.1/cu121, SAM 3, ProPainter deps, pytorch_kinematics,
# mujoco, torchsdf, pytorch3d, gsplat, the compiled RoboGS CUDA extensions,
# and the editable `spaces` package. ~15–30 min; needs a CUDA toolkit + git + conda.
scripts/create_spaces_env.sh
conda activate SPACES
```

Verify, then confirm you have a CUDA GPU with **≥ 16 GB VRAM** (24 GB comfortable;
verified on an RTX 4090):

```bash
python -c "import spaces; print('spaces OK')"
python -m spaces.pipeline.stream --help | head
```

Tools are invoked as modules (`python -m spaces.<...>`); there are no console scripts.

## Model weights

Weights are **not** redistributed here; each carries its own license.

| Model | Location | How to get it |
|-------|----------|---------------|
| **SAM 3** (3.3 GB) | `~/.cache/modelscope/hub/models/facebook/sam3/sam3.pt` | `modelscope download --model facebook/sam3` (or pass `--sam3_checkpoint`). |
| **ProPainter** (192 MB) | `thirdparty/ProPainter/weights/*.pth` | Auto-downloaded on first inpaint, or per the ProPainter repo. |
| **RoboGS Gaussians** (~160 MB / robot) | `assets/<target>/robogs/semantic_3dgs/` | Required for rendering ([step 6](pipeline.md#step-6--render--composite-the-target-robot)); robot-specific. Obtain from the release/authors or train with RoboGS. The small render *inputs* under `assets/<target>/data/` are included. |
