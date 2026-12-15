#!/usr/bin/env python3
"""
Render a RoboGS 4D Gaussian-splatting robot using the vendored ``thirdparty/robogs``.

This wraps RoboGS's ``robogs/4drender.py`` entry (which builds a ``Config`` and
runs ``runner.Runner.eval`` then ``export_render_videos``). It wires the RoboGS
**assets / data / outputs** into this codebase:

    asset   : <repo>/assets/<robot>/...                   (MJCF/URDF + meshes; referenced by the semantics JSON's ``mjcf`` path)
    mjcf    : <repo>/assets/<case>/mjcf/                  (robot description + meshes)
    data    : <repo>/assets/<case>/data/                  (semantics config, bind pose, trajectory)
    robogs  : <repo>/assets/<case>/robogs/semantic_3dgs/  (trained semantic Gaussians = render input)
    output  : <repo>/data/robogs_render/<case>/           (rendered frames + mp4, in THIS repo)

The bundled ``franka_leap`` case runs out of the box (its data + trained
semantic Gaussians ship under ``thirdparty/robogs``). New cases follow the
RoboGS convention (see ``thirdparty/robogs/README.md`` step 1-7):

    assets/<case>/robogs/filtered_colmap        # COLMAP dataset (images + sparse/0)
    data/<case>/config/<case>_semantics.json    # mjcf + joint_names + semantic_groups
    data/<case>/initial_poses/<case>_initial.npy
    data/<case>/trajectories/<case>.npy         # (T, D) target joint angles per frame
    assets/<case>/robogs/semantic_3dgs/scene_with_auto_semantics.ply
    assets/<case>/robogs/semantic_3dgs/stats.json

RoboGS resolves the MJCF path inside the semantics JSON relative to its own
root, so this script always runs ``4drender.py`` with ``cwd = <robogs_root>``.

Requirements: the RoboGS runtime env (gsplat, mujoco, the compiled
``diff-surfel-rasterization`` / ``simple-knn`` extensions, nerfview, viser,
tyro, imageio) + a CUDA GPU + ffmpeg. Use the ``robogs`` conda env:
``--python`` defaults to ``sys.executable`` (the interpreter running this module),
so activating the ``SPACES`` env is enough — override only if you want the child
gsplat process to use a different env than the one running this wrapper.

Examples
--------
# bundled example (fixed side_left camera), render + export mp4:
python -m spaces.rendering.render_embodiment --case franka_leap --export_video

# just print the underlying robogs command without running it:
python -m spaces.rendering.render_embodiment --case franka_leap --dry_run
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from spaces.config import apply_config

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_ROBOGS_ROOT = REPO_ROOT / "thirdparty" / "robogs"
# RoboGS inputs are per embodiment, so they live with the embodiment rather than inside
# the vendored checkout: assets/<case>/{data,robogs}/. The vendored tree holds CODE.
ASSET_ROOT = REPO_ROOT / "assets"

# The trained-Gaussian subdirectory. Both spellings exist in the wild -- the shipped
# franka_leap case was 2dgs, every embodiment produced since is 3dgs -- and hardcoding one
# meant the other resolved to a path that does not exist, which surfaces only when the
# renderer fails to load it. Discovered instead, preferring what is actually on disk.
SEMANTIC_DIRS = ("semantic_3dgs", "semantic_2dgs")


def semantic_subdir(case: str, asset_root: Path | None = None) -> str:
    """Which of ``semantic_{3,2}dgs`` this case uses, RELATIVE to its robogs dir."""
    base = (asset_root or ASSET_ROOT) / case / "robogs"
    for name in SEMANTIC_DIRS:
        if (base / name).is_dir():
            return name
    return SEMANTIC_DIRS[0]


def semantic_dir(case: str, asset_root: Path | None = None) -> Path:
    """``<asset_root>/<case>/robogs/semantic_{3,2}dgs``, whichever exists."""
    root = asset_root or ASSET_ROOT
    return root / case / "robogs" / semantic_subdir(case, root)
DEFAULT_ROBOGS_PYTHON = os.environ.get("ROBOGS_PYTHON", sys.executable)

# Per-case path layout, relative to <robogs_root>. Anything left as None is
# derived from the generic RoboGS convention in _resolve_case().
# Only what DIFFERS from the generic per-embodiment layout. Everything path-shaped is
# derived, so a new embodiment needs no entry here at all -- dropping its directory into
# assets/ is enough.
CASES: dict[str, dict] = {
    "franka_leap": {
        "data_dir": None,
        "render_camera_source": "fixed",
        "render_camera_config": "franka_leap/robogs/eval_camera_fixed.json",
        "render_views": "side_left",
    },
}


def _generic_layout(case: str, asset_root: Path | None = None) -> dict:
    """Per-case paths, relative to the ASSET root (was: relative to --robogs_root).

    Kept RELATIVE on purpose. Returning absolute paths baked in one repo's assets/ and
    silently ignored any caller that passed a different root -- ``Path("/a") / "/b"`` is
    ``/b`` -- which breaks relocating the asset tree, and that is exactly what a test was
    holding in place. Relative values plus an explicit root keep both properties: the
    embodiment is self-contained, and the tree can live somewhere else.

    Only ``--robogs_root`` still points at the vendored checkout, which now holds CODE
    alone.
    """
    sem = f"robogs/{semantic_subdir(case, asset_root)}"
    return {
        "data_dir": f"{case}/robogs/filtered_colmap",
        "semantic_ply": f"{case}/{sem}/scene_with_auto_semantics.ply",
        "semantic_stats": f"{case}/{sem}/stats.json",
        "semantic_config": f"{case}/data/config/{case}_semantics.json",
        "bind_pose": f"{case}/data/initial_poses/{case}_initial.npy",
        "trajectory": f"{case}/data/trajectories/{case}.npy",
        "render_camera_source": "dataset",
        "render_camera_config": None,
        "render_views": "view1,view2",
    }


def _resolve_case(args: argparse.Namespace) -> dict:
    assets = Path(getattr(args, "asset_root", None) or ASSET_ROOT).expanduser().resolve()
    layout = dict(_generic_layout(args.case, assets))
    layout.update(CASES.get(args.case, {}))
    root = Path(args.robogs_root).expanduser().resolve()

    def pick(rel_key: str, override: str | None) -> Path | None:
        if override:
            return Path(override).expanduser().resolve()
        rel = layout.get(rel_key)
        # Every layout path is relative to the ASSET root now; the robogs root holds code.
        return (assets / rel).resolve() if rel else None

    render_camera_source = args.render_camera_source or layout["render_camera_source"]
    data_dir = pick("data_dir", args.data_dir)
    if args.data_dir is None and data_dir is not None and not data_dir.is_dir():
        stub = (assets / f"{args.case}/data/render_stub_dataset").resolve()
        if stub.is_dir():
            data_dir = stub
        elif render_camera_source == "fixed":
            data_dir = None

    return {
        "root": root,
        "asset_root": assets,
        "data_dir": data_dir,
        "semantic_ply": pick("semantic_ply", args.semantic_ply),
        "semantic_stats": pick("semantic_stats", args.semantic_stats),
        "semantic_config": pick("semantic_config", args.semantic_config),
        "bind_pose": pick("bind_pose", args.bind_pose),
        "trajectory": pick("trajectory", args.trajectory),
        "render_camera_source": render_camera_source,
        "render_camera_config": pick("render_camera_config", args.render_camera_config),
        "render_views": args.render_views or layout["render_views"],
    }


def _build_cmd(python: str, paths: dict, output_dir: Path, args: argparse.Namespace) -> list[str]:
    cmd = [
        python, "robogs/4drender.py", "default",
        "--semantic-ply-path", str(paths["semantic_ply"]),
        "--semantic-transform-stats", str(paths["semantic_stats"]),
        "--robot-semantic-config", str(paths["semantic_config"]),
        "--robot-initial-pose", str(paths["bind_pose"]),
        "--robot-joint-trajectory", str(paths["trajectory"]),
        "--robot-joint-trajectory-index", str(args.trajectory_index),
        "--render-camera-source", paths["render_camera_source"],
        "--render-views", paths["render_views"],
        "--output-dir", str(output_dir),
    ]
    if paths["data_dir"] is not None:
        cmd += ["--data-dir", str(paths["data_dir"])]
    if paths["render_camera_source"] == "fixed":
        if not paths["render_camera_config"]:
            raise SystemExit("render_camera_source=fixed requires --render_camera_config.")
        cmd += ["--render-camera-config", str(paths["render_camera_config"])]
    if args.export_video:
        cmd += ["--export-video", "--export-video-fps", str(args.export_video_fps)]
    cmd += args.extra
    return cmd


def main() -> int:
    p = argparse.ArgumentParser(
        description="Render a RoboGS 4DGS robot (wraps thirdparty/robogs 4drender).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--case", default="franka_leap",
                   help="Case name; derives default asset/data/result paths.")
    p.add_argument("--robogs_root", default=str(DEFAULT_ROBOGS_ROOT),
                   help="the vendored RoboGS checkout — CODE only; render inputs live "
                        "under --asset_root.")
    p.add_argument("--asset_root", default=str(ASSET_ROOT),
                   help="root of the per-embodiment asset tree, "
                        "<asset_root>/<case>/{mjcf,data,robogs}/.")
    p.add_argument("--output_dir", default=None,
                   help="Render output dir. Default: <repo>/data/robogs_render/<case>.")
    # Per-input overrides (default derived from --case).
    p.add_argument("--data_dir", default=None)
    p.add_argument("--semantic_ply", default=None)
    p.add_argument("--semantic_stats", default=None)
    p.add_argument("--semantic_config", default=None)
    p.add_argument(
        "--bind_pose",
        default=None,
        help="FK bind/capture pose of the semantic Gaussian model.",
    )
    p.add_argument("--trajectory", default=None)
    p.add_argument("--trajectory_index", type=int, default=0,
                   help="Which trajectory to use when the .npy is (B, T, D).")
    # Camera / output.
    p.add_argument("--render_camera_source", choices=["dataset", "fixed"], default=None)
    p.add_argument("--render_camera_config", default=None)
    p.add_argument("--render_views", default=None)
    p.add_argument("--export_video", action="store_true")
    p.add_argument("--export_video_fps", type=int, default=30)
    # Execution.
    p.add_argument("--python", default=DEFAULT_ROBOGS_PYTHON,
                   help="Python interpreter of the RoboGS env (gsplat/mujoco/CUDA ext).")
    p.add_argument("--dry_run", action="store_true", help="Print the command, do not run.")
    p.add_argument("extra", nargs="*", help="Extra flags forwarded to 4drender.py.")
    apply_config(p, "rendering.render_embodiment")
    args = p.parse_args()

    paths = _resolve_case(args)
    root = paths["root"]
    if not (root / "robogs" / "4drender.py").is_file():
        raise SystemExit(f"robogs not found under {root} (expected robogs/4drender.py).")

    output_dir = (Path(args.output_dir).expanduser().resolve()
                  if args.output_dir
                  else (REPO_ROOT / "data" / "robogs_render" / args.case).resolve())

    # Validate required inputs.
    required = ["semantic_ply", "semantic_stats", "semantic_config", "bind_pose", "trajectory"]
    if paths["render_camera_source"] == "dataset":
        required.insert(0, "data_dir")
    missing = [k for k in required if not paths[k] or not Path(paths[k]).exists()]
    if missing:
        print(f"[render_embodiment] missing inputs for case '{args.case}':", file=sys.stderr)
        for k in missing:
            print(f"  - {k}: {paths[k]}", file=sys.stderr)
        raise SystemExit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = _build_cmd(args.python, paths, output_dir, args)

    print(f"[render_embodiment] case={args.case} robogs_root={root}")
    print(f"[render_embodiment] output_dir={output_dir}")
    print(f"[render_embodiment] cwd={root}")
    print("[render_embodiment] cmd:\n  " + " ".join(cmd))
    if args.dry_run:
        return 0

    if not Path(args.python).exists():
        raise SystemExit(
            f"Python interpreter for RoboGS not found: {args.python}. Pass --python or set "
            f"$ROBOGS_PYTHON to the SPACES (or robogs) env interpreter."
        )
    # robogs' runner.py imports pycolmap at module scope, so an env without it kills
    # the child before it does anything. Repair it here (exports PYTHONPATH, which the
    # child inherits) rather than relying on the shell launcher: a run started outside
    # The streaming orchestrator lost every render to exactly this.
    from .robogs_runtime import ensure_pycolmap
    ensure_pycolmap()

    # RoboGS resolves the MJCF path (in the semantics JSON) relative to its own
    # root, so run from there.
    proc = subprocess.run(cmd, cwd=str(root))
    if proc.returncode == 0:
        print(f"[render_embodiment] done -> {output_dir}")
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())
