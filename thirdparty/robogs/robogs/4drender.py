import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import tyro
from typing_extensions import Literal

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from runner import Runner


@dataclass
class Config:
    data_dir: Optional[str] = None
    semantic_ply_path: Optional[str] = None
    fixed_camera_index: int = 0
    output_dir: Optional[str] = None

    render_views: str = "view1,view2"
    render_camera_config: Optional[str] = None
    render_camera_source: Literal["dataset", "fixed"] = "dataset"
    render_camera_indices: str = ""
    render_output_frame: Literal["scene", "robot"] = "scene"
    render_static_frame: bool = False
    render_frame_stride: int = 1
    render_max_frames_per_stage: int = 0
    render_skip_existing: bool = False
    render_bridge_rotate_sh: bool = False
    render_deform_rotate_sh: bool = False

    semantic_transform_stats: Optional[str] = None
    semantic_robot_ply_output: Optional[str] = None

    robot_semantic_config: Optional[str] = None
    robot_initial_pose: Optional[str] = None
    robot_joint_trajectory: Optional[str] = None
    robot_joint_trajectory_index: int = 0

    export_video: bool = False
    export_video_fps: int = 30
    export_video_output_dir: Optional[str] = None
    export_video_views: str = ""


VIDEO_PHASE_ORDER = ("deform_robot",)
VIDEO_FRAME_PATTERN = re.compile(r"^(?P<phase>.+)_step(?P<step>\d+)\.png$")


def _collect_video_frames(view_dir: Path):
    grouped = defaultdict(list)
    for path in view_dir.iterdir():
        if not path.is_file() or path.suffix.lower() != ".png":
            continue
        match = VIDEO_FRAME_PATTERN.match(path.name)
        if match is None:
            continue
        grouped[match.group("phase")].append((int(match.group("step")), path))

    phases = [phase for phase in VIDEO_PHASE_ORDER if phase in grouped]
    phases.extend(sorted(phase for phase in grouped if phase not in VIDEO_PHASE_ORDER))

    frames = []
    for phase in phases:
        frames.extend(path for _, path in sorted(grouped[phase], key=lambda item: item[0]))
    return frames, grouped


def _build_video(frames, output_path: Path, fps: int):
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg not found in PATH. Please install ffmpeg first.")
    if fps <= 0:
        raise ValueError(f"export_video_fps must be positive, got {fps}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_parent = output_path.parent / ".tmp_video_frames"
    tmp_parent.mkdir(parents=True, exist_ok=True)

    try:
        with tempfile.TemporaryDirectory(prefix=f".{output_path.stem}_", dir=tmp_parent) as tmp_dir_name:
            tmp_dir = Path(tmp_dir_name)
            for index, src in enumerate(frames):
                dst = tmp_dir / f"frame_{index:06d}.png"
                try:
                    dst.symlink_to(src.resolve())
                except OSError:
                    shutil.copy2(src, dst)

            cmd = [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "warning",
                "-y",
                "-framerate",
                str(fps),
                "-i",
                str(tmp_dir / "frame_%06d.png"),
                "-vf",
                "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "18",
                str(output_path),
            ]
            subprocess.run(cmd, check=True)
    finally:
        shutil.rmtree(tmp_parent, ignore_errors=True)


def _parse_export_video_views(render_dir: Path, views_text: str):
    requested = (views_text or "").strip()
    if requested.lower() in {"", "all", "*"}:
        skip_dirs = {"ckpts", "renders", "stats", "tb", "videos"}
        view_dirs = sorted(path for path in render_dir.iterdir() if path.is_dir() and path.name not in skip_dirs)
        if view_dirs:
            return [(path.name, path) for path in view_dirs]
        return [(render_dir.name, render_dir)]

    return [(name.strip(), render_dir / name.strip()) for name in requested.split(",") if name.strip()]


def export_render_videos(render_dir: str, output_dir: Optional[str], views: str, fps: int):
    render_dir = Path(render_dir).resolve()
    if not render_dir.is_dir():
        raise FileNotFoundError(f"Render output directory not found: {render_dir}")

    output_dir = Path(output_dir).resolve() if output_dir else render_dir / "videos"
    exported = []
    for view_name, view_dir in _parse_export_video_views(render_dir, views):
        if not view_dir.is_dir():
            raise FileNotFoundError(f"Rendered view directory not found: {view_dir}")
        frames, grouped = _collect_video_frames(view_dir)
        if not frames:
            print(f"[video/{view_name}] no dynamic step frames found, skipped")
            continue

        counts = ", ".join(f"{phase}: {len(items)}" for phase, items in sorted(grouped.items()))
        print(f"[video/{view_name}] {counts}, total: {len(frames)}, first: {frames[0].name}, last: {frames[-1].name}")
        output_path = output_dir / f"{view_name.replace(os.sep, '_')}_{fps}fps.mp4"
        _build_video(frames, output_path, fps)
        print(f"[video/{view_name}] wrote: {output_path}")
        exported.append(output_path)

    if not exported:
        raise RuntimeError(f"No videos were exported from {render_dir}")
    return exported


def require_cli_path(value: Optional[str], flag: str) -> str:
    if value is None or not str(value).strip():
        raise ValueError(f"{flag} is required.")
    return str(value).strip()


def main():
    configs = {
        "default": (
            "Render a semantic 3DGS asset with MJCF FK deformation.",
            Config(),
        ),
    }
    cfg = tyro.extras.overridable_config_cli(configs)

    if cfg.render_camera_source == "dataset":
        cfg.data_dir = require_cli_path(cfg.data_dir, "--data-dir")
    elif cfg.data_dir is not None and str(cfg.data_dir).strip():
        cfg.data_dir = str(cfg.data_dir).strip()
    else:
        cfg.data_dir = None
    cfg.semantic_ply_path = require_cli_path(cfg.semantic_ply_path, "--semantic-ply-path")
    cfg.output_dir = require_cli_path(cfg.output_dir, "--output-dir")
    cfg.result_dir = cfg.output_dir
    if cfg.render_camera_source == "fixed":
        cfg.render_camera_config = require_cli_path(cfg.render_camera_config, "--render-camera-config")

    runner = Runner(local_rank=0, world_rank=0, world_size=1, cfg=cfg)
    runner.eval(step=0, ply_file=cfg.semantic_ply_path, outpath=cfg.output_dir)

    if cfg.export_video:
        export_render_videos(
            render_dir=cfg.output_dir,
            output_dir=cfg.export_video_output_dir,
            views=cfg.export_video_views,
            fps=cfg.export_video_fps,
        )


if __name__ == "__main__":
    main()
