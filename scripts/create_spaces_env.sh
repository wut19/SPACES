#!/usr/bin/env bash
# Create the unified `SPACES` conda env with EVERYTHING the pipeline needs.
#
# Combines what previously lived in the `sam3` env (sam3 masking, ProPainter
# inpainting, silhouette-based extrinsic fitter, spaces.cei alignment) and the
# `robogs` env (gsplat + compiled diff-surfel-rasterization / simple-knn used
# by `spaces.rendering.render_embodiment`). Both stacks are already pinned to
# torch 2.5.1 / cu121, so the compiled CUDA extensions share an ABI.
#
# Usage:
#   scripts/create_spaces_env.sh                # default env name SPACES
#   ENV=my-env scripts/create_spaces_env.sh     # override
#
# After this finishes, `python -m spaces.pipeline.stream --dry_run` should work
# out of the box.

set -euo pipefail

ENV="${ENV:-SPACES}"
PYVER="${PYVER:-3.10}"
CUDA="${CUDA:-cu121}"
TORCH_VER="${TORCH_VER:-2.5.1}"
TV_VER="${TV_VER:-0.20.1}"

# ── locate conda ───────────────────────────────────────────────
if command -v conda >/dev/null 2>&1; then
    CONDA_BIN=$(command -v conda)
else
    echo "conda not found in PATH; install miniconda first." >&2
    exit 1
fi
CONDA_BASE="$(${CONDA_BIN} info --base)"

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

# ── 1. create env ─────────────────────────────────────────────
echo "[create_spaces_env] creating $ENV (python $PYVER)"
"$CONDA_BIN" create -y -n "$ENV" python="$PYVER"

PY="$CONDA_BASE/envs/$ENV/bin/python"
"$PY" -m pip install --upgrade pip

# Pin setuptools < 80: setuptools 80 removed the standalone ``pkg_resources``
# module, which several legacy setup.py-based CUDA extensions we build later
# (TorchSDF, pytorch3d, diff-surfel-rasterization, simple-knn) still import.
# Wheel + packaging are just utility deps their build backends need.
"$PY" -m pip install "setuptools<80" wheel packaging

# ── 2. PyTorch 2.5.1 / cu121 (matches sam3 + robogs ABI) ──────
echo "[create_spaces_env] installing torch $TORCH_VER + torchvision $TV_VER ($CUDA)"
"$PY" -m pip install --index-url "https://download.pytorch.org/whl/$CUDA" \
    "torch==$TORCH_VER" "torchvision==$TV_VER"

# Pin torch/numpy so downstream builds don't upgrade them.
CONSTRAINTS="/tmp/spaces_constraints.txt"
cat > "$CONSTRAINTS" <<EOF
torch==$TORCH_VER
torchvision==$TV_VER
numpy==1.26.4
setuptools<80
EOF

# ── 3. runtime deps (both stacks) ─────────────────────────────
echo "[create_spaces_env] runtime deps"
"$PY" -m pip install -c "$CONSTRAINTS" \
    "numpy==1.26.4" "scipy==1.11.4" "opencv-python==4.11.0.86" "trimesh==4.12.2" "pycollada==0.9.3" \
    "imageio==2.37.3" imageio-ffmpeg "av==17.1.0" "mujoco==3.10.0" \
    "timm==1.0.27" einops addict scikit-image cma "plotly==6.8.0" \
    h5py pyyaml tqdm lxml termcolor ftfy regex iopath huggingface_hub typing_extensions \
    pycocotools splines psutil "plyfile<1.1" \
    scikit-learn torchmetrics open3d lpips tensorly einops-exts tensorboard \
    # undeclared runtime deps discovered while running the pipeline:
    #   pycocotools psutil       -> sam3
    #   pycollada                -> trimesh .dae loading (URDF visual meshes;
    #                               extrinsic gui_web / fit_extrinsic silhouettes)
    #   splines                  -> nerfview
    #   plyfile<1.1              -> compat with pinned numpy 1.26
    #   scikit-learn / torchmetrics / open3d / lpips / tensorly / einops-exts / tensorboard
    #                            -> robogs runner.py + gsplat_trainer.py

# ── 4. sam3 (from vendored source) + ProPainter deps ──────────
echo "[create_spaces_env] installing vendored sam3"
"$PY" -m pip install -c "$CONSTRAINTS" --no-deps ./thirdparty/sam3
# ProPainter has no package on PyPI; its own deps (av, timm, scikit-image, ...)
# were installed above. spaces.inpainting drives it from thirdparty/ProPainter.

# ── 5. pytorch_kinematics + torchsdf + pytorch3d ──────────────
echo "[create_spaces_env] pytorch_kinematics + torchsdf + pytorch3d"
"$PY" -m pip install -c "$CONSTRAINTS" "pytorch_kinematics==0.10.0"

# torchsdf: wheel ships only _C.so, copy the repo's python wrappers next to it.
"$PY" -m pip install -c "$CONSTRAINTS" --no-build-isolation \
    "git+https://github.com/wrc042/TorchSDF.git"
rm -rf /tmp/TorchSDF_src
git clone --quiet --depth 1 https://github.com/wrc042/TorchSDF.git /tmp/TorchSDF_src
# The TorchSDF wheel ships only ``_C.so`` with no ``__init__.py`` (torchsdf is
# thus a PEP-420 namespace package and ``torchsdf.__file__`` is None). Locate
# the install dir via importlib's find_spec instead so this works either way.
TORCHSDF_DIR="$("$PY" -c '
import importlib.util
spec = importlib.util.find_spec("torchsdf")
if spec is None:
    raise SystemExit("torchsdf not found")
locs = list(spec.submodule_search_locations or [])
if not locs:
    raise SystemExit("torchsdf has no submodule_search_locations")
print(locs[0])
')"
cp /tmp/TorchSDF_src/torchsdf/*.py "$TORCHSDF_DIR/" || true

# pytorch3d (optional but needed for --n_surface_points > 0). Source build.
export FORCE_CUDA=1 TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9}" MAX_JOBS="${MAX_JOBS:-8}"
"$PY" -m pip install -c "$CONSTRAINTS" --no-build-isolation \
    "git+https://github.com/facebookresearch/pytorch3d.git@stable"

# ── 6. RoboGS (gsplat + compiled CUDA extensions) ─────────────
# Everything RoboGS needs to render is vendored under ``thirdparty/``:
#   thirdparty/gsplat        (@ ec3e715f — the PyPI wheel omits its
#                             pure-Python ``optimizers`` submodule)
#   thirdparty/fused-ssim    (@ 1272e21a — not on PyPI)
#   thirdparty/pycolmap      (@ cc7ea4b  — the rmbrualla fork with the
#                             pure-Python SceneManager; the PyPI package
#                             of the same name is a different thing)
#   thirdparty/robogs/robogs/submodules/{diff-surfel-rasterization,
#                                       simple-knn}
# Provenance / upstream commit hash for each is in ``COMMIT_INFO.txt``
# alongside the source.
echo "[create_spaces_env] gsplat + fused-ssim + pycolmap (vendored)"
# parquet writer for the LeRobot export (scripts/cei_to_lerobot.py)
"$PY" -m pip install -c "$CONSTRAINTS" "pyarrow==20.0.0"
"$PY" -m pip install -c "$CONSTRAINTS" "nerfview==0.1.3" viser "tyro==1.0.13"
"$PY" -m pip install -c "$CONSTRAINTS" --no-build-isolation \
    ./thirdparty/gsplat \
    ./thirdparty/fused-ssim \
    ./thirdparty/pycolmap

echo "[create_spaces_env] compiling diff-surfel-rasterization + simple-knn"
"$PY" -m pip install -c "$CONSTRAINTS" --no-build-isolation \
    ./thirdparty/robogs/robogs/submodules/diff-surfel-rasterization \
    ./thirdparty/robogs/robogs/submodules/simple-knn

# ── 7. the spaces package (editable) ────────────────────────────
echo "[create_spaces_env] spaces package"
"$PY" -m pip install -e . --no-deps

# ── 8. sanity check ───────────────────────────────────────────
echo "[create_spaces_env] sanity check"
"$PY" <<'PY'
import importlib, sys
required = [
    "torch", "torchvision", "cv2", "av", "scipy", "trimesh", "imageio",
    "mujoco", "timm", "pytorch_kinematics", "torchsdf", "pytorch3d",
    "gsplat", "nerfview", "viser", "tyro", "sam3", "spaces",
]
missing = []
for m in required:
    try:
        importlib.import_module(m)
    except Exception as e:
        missing.append(f"{m}  ({type(e).__name__}: {e})")
print("torch:", __import__("torch").__version__,
      "gsplat:", __import__("gsplat").__version__)
if missing:
    print("MISSING:")
    for m in missing:
        print("  " + m)
    sys.exit(1)
print("all imports OK")
PY

echo
echo "[create_spaces_env] done. Activate with:"
echo "    conda activate $ENV"
echo "and run:"
echo "    python -m spaces.pipeline.stream --dry_run"
