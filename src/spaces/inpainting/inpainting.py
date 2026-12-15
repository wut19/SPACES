#!/usr/bin/env python3
"""Run ProPainter inpainting for a single video or a CEI dataset directory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from spaces import layout
from spaces.config import apply_config

REPO_ROOT = Path(__file__).resolve().parents[3]


DEFAULT_PROPAINTER_DIR = str(REPO_ROOT / "thirdparty" / "ProPainter")
DEFAULT_CAMERAS = ("wrist", "ext1", "ext2")


def _load_pipeline():
    from .propainter_pipeline import get_video_fps, run_propainter_inpainting

    return get_video_fps, run_propainter_inpainting


def find_cei_episodes(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir).expanduser().resolve()
    episodes = []
    for json_path in root.rglob("*.json"):
        if json_path.stem == json_path.parent.name:
            episodes.append(json_path.parent)
    return sorted(set(episodes))


def camera_video_path(episode_dir: Path, camera: str) -> Path:
    filename = "wrist1.mp4" if camera == "wrist" else f"{camera}.mp4"
    return episode_dir / filename


def get_video_frame_count(video_path: Path) -> int:
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n_frames <= 0:
        raise RuntimeError(f"Could not read frame count from {video_path}")
    return n_frames


def inpainting_output_complete(output_dir: Path, video_path: Path) -> tuple[bool, str]:
    video_name = video_path.stem
    result_path = output_dir / video_name / "inpaint_out.mp4"
    if not result_path.is_file():
        return False, "missing inpaint_out.mp4"
    expected = get_video_frame_count(video_path)
    actual = get_video_frame_count(result_path)
    if actual != expected:
        return False, f"inpaint frame count {actual} != source frame count {expected}"
    return True, f"{actual} frames"


def run_one(
    *,
    video_path: Path,
    mask_dir: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    get_video_fps, run_propainter_inpainting = _load_pipeline()
    fps = args.save_fps if args.save_fps is not None else get_video_fps(str(video_path))
    save_root = run_propainter_inpainting(
        video_path=str(video_path),
        mask_dir=str(mask_dir),
        propainter_dir=args.propainter_dir,
        output_dir=str(output_dir),
        fps=fps,
        height=args.height,
        width=args.width,
        resize_ratio=args.resize_ratio,
        max_decode_frames=args.max_decode_frames,
        mask_dilation=args.mask_dilation,
        ref_stride=args.ref_stride,
        neighbor_length=args.neighbor_length,
        subvideo_length=args.subvideo_length,
        raft_iter=args.raft_iter,
        use_fp16=args.fp16,
        save_frames=args.save_frames,
    )
    summary_path = output_dir / "inpainting_summary.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"video: {video_path.resolve()}\n")
        f.write(f"mask_dir: {mask_dir.resolve()}\n")
        f.write(f"output_dir: {output_dir.resolve()}\n")
        f.write(f"save_root: {Path(save_root).resolve()}\n")
        f.write(f"fps: {fps}\n")
        f.write(f"propainter_dir: {Path(args.propainter_dir).resolve()}\n")
    return Path(save_root)


def add_propainter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--propainter_dir", default=DEFAULT_PROPAINTER_DIR)
    parser.add_argument("--height", type=int, default=-1)
    parser.add_argument("--width", type=int, default=-1)
    parser.add_argument("--resize_ratio", type=float, default=1.0)
    parser.add_argument("--max_decode_frames", type=int, default=2000,
                        help="Refuse a clip longer than this (0 = no limit). "
                             "ProPainter reads the whole video into one in-memory "
                             "tensor and dies inside libswscale well below the "
                             "pipeline's --max_episode_frames, which is sized for "
                             "SAM3 and chunks.")
    parser.add_argument("--mask_dilation", type=int, default=8)
    parser.add_argument("--ref_stride", type=int, default=10)
    parser.add_argument("--neighbor_length", type=int, default=10)
    parser.add_argument("--subvideo_length", type=int, default=80)
    parser.add_argument("--raft_iter", type=int, default=32)
    parser.add_argument("--save_fps", type=float, default=None)
    parser.add_argument("--save_frames", action="store_true")
    parser.add_argument("--fp16", action="store_true")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ProPainter inpainting.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--video", help="Single input video path.")
    source.add_argument("--input_dir", help="CEI dataset root containing episode JSON and videos.")
    parser.add_argument("--mask_dir", help="Single-video mask directory.")
    parser.add_argument("--mask_root", help="Dataset mask root produced by obtain_mask.py.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS), choices=list(DEFAULT_CAMERAS))
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Dataset mode: skip a camera when inpaint_out.mp4 already matches the source frame count.",
    )
    add_propainter_args(parser)
    apply_config(parser, "inpainting.inpainting")
    args = parser.parse_args()
    if args.video and not args.mask_dir:
        parser.error("--video requires --mask_dir")
    if args.input_dir and not args.mask_root:
        parser.error("--input_dir requires --mask_root")
    return args


def main() -> int:
    args = parse_args()
    output_root = Path(args.output_dir).expanduser().resolve()

    if args.video:
        save_root = run_one(
            video_path=Path(args.video).expanduser().resolve(),
            mask_dir=Path(args.mask_dir).expanduser().resolve(),
            output_dir=output_root,
            args=args,
        )
        print(f"Wrote inpainting output: {save_root}")
        return 0

    input_root = Path(args.input_dir).expanduser().resolve()
    mask_root = Path(args.mask_root).expanduser().resolve()
    episodes = find_cei_episodes(input_root)
    records = []
    failed = 0
    for episode_dir in episodes:
        rel = episode_dir.relative_to(input_root)
        for camera in args.cameras:
            video_path = camera_video_path(episode_dir, camera)
            mask_dir = layout.mask_dir(mask_root, rel, camera)
            out_dir = layout.inpaint_dir(output_root, rel, camera)
            try:
                if not video_path.is_file():
                    raise FileNotFoundError(video_path)
                if not mask_dir.is_dir():
                    raise FileNotFoundError(mask_dir)
                if args.skip_existing:
                    complete, reason = inpainting_output_complete(out_dir, video_path)
                    if complete:
                        print(f"[SKIP] {episode_dir} {camera}: {reason}")
                        records.append(
                            {
                                "status": "SKIP",
                                "episode": str(episode_dir),
                                "camera": camera,
                                "video": str(video_path),
                                "mask_dir": str(mask_dir),
                                "save_root": str(out_dir / video_path.stem),
                                "reason": reason,
                            }
                        )
                        continue
                    print(f"[RUN] {episode_dir} {camera}: {reason}")
                save_root = run_one(
                    video_path=video_path,
                    mask_dir=mask_dir,
                    output_dir=out_dir,
                    args=args,
                )
            except Exception as exc:
                failed += 1
                print(f"[FAIL] {episode_dir} {camera}: {exc}")
                records.append({"status": "FAIL", "episode": str(episode_dir), "camera": camera, "error": str(exc)})
                if not args.continue_on_error:
                    raise
            else:
                print(f"[OK] {episode_dir} {camera} -> {save_root}")
                records.append(
                    {
                        "status": "OK",
                        "episode": str(episode_dir),
                        "camera": camera,
                        "video": str(video_path),
                        "mask_dir": str(mask_dir),
                        "save_root": str(save_root),
                    }
                )

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "inpainting_dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(
            {
                "input_dir": str(input_root),
                "mask_root": str(mask_root),
                "output_dir": str(output_root),
                "records": records,
            },
            f,
            indent=2,
        )
        f.write("\n")
    print(f"Wrote dataset summary: {summary_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
