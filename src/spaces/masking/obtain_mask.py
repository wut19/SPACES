#!/usr/bin/env python3
"""Run SAM3 masks for a single video or a CEI dataset directory."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

import cv2

import torch

from spaces import layout
from spaces.config import apply_config, parse_camera_overrides


DEFAULT_CAMERAS = ("wrist", "ext1", "ext2")


def _load_pipeline():
    from .sam3_pipeline import (
        build_sam3_model,
        run_sam3_segmentation,
        run_sam3_segmentation_with_model,
    )

    return build_sam3_model, run_sam3_segmentation, run_sam3_segmentation_with_model


def find_cei_episodes(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir).expanduser().resolve()
    episodes = []
    for json_path in root.rglob("*.json"):
        if json_path.name == "convert_summary.txt":
            continue
        if json_path.stem == json_path.parent.name:
            episodes.append(json_path.parent)
    return sorted(set(episodes))


def camera_video_path(episode_dir: Path, camera: str) -> Path:
    filename = "wrist1.mp4" if camera == "wrist" else f"{camera}.mp4"
    return episode_dir / filename


def get_video_frame_count(video_path: Path) -> int:
    cap = cv2.VideoCapture(str(video_path))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    if n_frames <= 0:
        raise RuntimeError(f"Could not read frame count from {video_path}")
    return n_frames


def mask_output_complete(output_dir: Path, source_path: Path) -> tuple[bool, str]:
    mask_dir = output_dir / "masks"
    summary_path = output_dir / "mask_summary.txt"
    if not mask_dir.is_dir():
        return False, "missing masks directory"
    if not summary_path.is_file():
        return False, "missing mask_summary.txt"

    expected = get_video_frame_count(source_path) if source_path.is_file() else len(list_image_files(source_path))
    actual = len([p for p in mask_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"])
    if actual != expected:
        return False, f"mask count {actual} != source frame count {expected}"
    return True, f"{actual} masks"


def list_image_files(frame_dir: Path) -> list[Path]:
    return sorted(
        p
        for p in frame_dir.iterdir()
        if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    )


def resolve_prompt_frame(source_path: Path, prompt_frame: int | None) -> int:
    if prompt_frame is not None:
        return int(prompt_frame)
    if source_path.is_dir():
        n_frames = len(list_image_files(source_path))
        if n_frames <= 0:
            raise RuntimeError(f"No frames found in {source_path}")
    else:
        n_frames = get_video_frame_count(source_path)
    return n_frames // 2


def output_episode_dir(episode_dir: Path, input_root: Path, output_root: Path) -> Path:
    return output_root / episode_dir.relative_to(input_root)


def run_one(
    *,
    source_path: Path,
    output_dir: Path,
    checkpoint: str,
    prompts: list[str],
    prompt_frame: int | None,
    prompt_every_n: int | None,
    frame_cache: str | None,
    model=None,
    max_mask_gap: int = 2,
    det_thresh: float = 0.6,
    keep_top_k: int = 0,
    n_prompt_frames: int = 3,
    seg_downscale: float = 1.0,
    sam3_compile: bool = False,
    temporal_stride: int = 1,
) -> tuple[Path, int, float]:
    _, run_sam3_segmentation, run_sam3_segmentation_with_model = _load_pipeline()
    # Only pin a single prompt frame if the user set one explicitly; otherwise
    # leave it None so the segmenter uses `n_prompt_frames` evenly-spaced frames.
    resolved_prompt_frame = None if prompt_frame is None else resolve_prompt_frame(source_path, prompt_frame)
    if model is None:
        mask_dir, n_frames, fps = run_sam3_segmentation(
            video_path=str(source_path),
            checkpoint=checkpoint,
            prompts=prompts,
            output_dir=str(output_dir),
            frame_cache=frame_cache,
            prompt_frame=resolved_prompt_frame,
            prompt_every_n=prompt_every_n,
            max_mask_gap=max_mask_gap,
            det_thresh=det_thresh,
            keep_top_k=keep_top_k,
            n_prompt_frames=n_prompt_frames,
            seg_downscale=seg_downscale,
            compile_model=sam3_compile,
            temporal_stride=temporal_stride,
        )
    else:
        mask_dir, n_frames, fps = run_sam3_segmentation_with_model(
            model,
            video_path=str(source_path),
            prompts=prompts,
            output_dir=str(output_dir),
            frame_cache=frame_cache,
            prompt_frame=resolved_prompt_frame,
            prompt_every_n=prompt_every_n,
            max_mask_gap=max_mask_gap,
            det_thresh=det_thresh,
            keep_top_k=keep_top_k,
            n_prompt_frames=n_prompt_frames,
            seg_downscale=seg_downscale,
            temporal_stride=temporal_stride,
        )
    summary_path = output_dir / "mask_summary.txt"
    output_dir.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        f.write(f"source: {source_path.resolve()}\n")
        f.write(f"mask_dir: {Path(mask_dir).resolve()}\n")
        f.write(f"frames: {n_frames}\n")
        f.write(f"fps: {fps}\n")
        f.write(f"prompts: {prompts}\n")
        f.write(f"sam3_prompt_frame: {resolved_prompt_frame}\n")
        f.write(f"sam3_prompt_every_n: {prompt_every_n}\n")
        f.write(f"max_mask_gap: {max_mask_gap}\n")
        f.write(f"sam3_det_thresh: {det_thresh}\n")
        f.write(f"sam3_keep_top_k: {keep_top_k}\n")
        f.write(f"sam3_prompt_frames: {n_prompt_frames}\n")
    return Path(mask_dir), n_frames, fps


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Obtain SAM3 masks.")
    source = parser.add_mutually_exclusive_group(required=False)
    source.add_argument("--video", help="Single input video path.")
    source.add_argument("--input_dir", help="CEI dataset root containing episode JSON and videos.")
    parser.add_argument("--output_dir", help="Output root.")
    parser.add_argument("--sam3_checkpoint", required=True, help="Path to sam3.pt.")
    parser.add_argument("--cameras", nargs="+", default=list(DEFAULT_CAMERAS), choices=list(DEFAULT_CAMERAS))
    parser.add_argument("--prompts", nargs="+", default=["robotic arm"])
    parser.add_argument(
        "--sam3_prompt_frame",
        type=int,
        default=None,
        help="0-based prompt frame. Default: middle frame of each input video.",
    )
    parser.add_argument(
        "--sam3_prompt_every_n",
        type=int,
        default=None,
        help="Add a SAM3 text prompt every N frames. Default: only --sam3_prompt_frame.",
    )
    parser.add_argument("--frame_cache", default=None, help="Single-video frame cache. Dataset mode uses per-video caches.")
    parser.add_argument(
        "--max_mask_gap",
        type=int,
        default=2,
        help="Fill empty mask spans up to this many frames when bounded by non-empty masks. Use 0 to disable.",
    )
    parser.add_argument(
        "--sam3_det_thresh",
        type=float,
        default=0.6,
        help="Detection gate for the merged multi-frame passes (sets SAM3's "
             "new_det_thresh + score_threshold_detection; built-in gate ~0.7). "
             "Lower = more low-confidence parts survive (recovers arm links) but "
             "risks grabbing nearby background; higher = stricter. <=0 keeps the "
             "built-in gate.",
    )
    parser.add_argument(
        "--sam3_keep_top_k",
        type=int,
        default=0,
        help="When merging, keep only the top-K highest-scoring objects per "
             "frame (safety cap against spurious detections once loosened). "
             "0 (default) merges every tracked object.",
    )
    parser.add_argument(
        "--sam3_prompt_frames",
        type=int,
        default=3,
        help="Number of evenly-spaced frames to (re-)detect the prompt at and "
             "merge (each runs its own SAM3 session; a single mid-clip detection "
             "drops the arm as it moves far from that pose). Ignored if "
             "--sam3_prompt_frame / --sam3_prompt_every_n is set. Time scales "
             "~linearly with this (≈33s/frame on a 316-frame clip).",
    )
    # Per-camera overrides (dataset mode). Primarily set via the YAML config as a
    # mapping, e.g.  masking.obtain_mask: {sam3_det_thresh_by_camera: {wrist: 0.5}}.
    # On the CLI, pass "camera=value" tokens: --sam3_det_thresh_by_camera wrist=0.5
    parser.add_argument("--sam3_det_thresh_by_camera", nargs="*", default=None,
                        help="Per-camera override of --sam3_det_thresh (dataset mode). "
                             "YAML mapping {cam: val} or CLI 'cam=val' tokens.")
    parser.add_argument("--sam3_prompt_frames_by_camera", nargs="*", default=None,
                        help="Per-camera override of --sam3_prompt_frames (dataset mode).")
    parser.add_argument("--sam3_keep_top_k_by_camera", nargs="*", default=None,
                        help="Per-camera override of --sam3_keep_top_k (dataset mode).")
    parser.add_argument("--seg_downscale", type=float, default=1.0,
                        help="Segment SAM3 at this fraction of the source resolution (e.g. "
                             "0.5 = half-res -> ~pixel-proportional speedup); masks are "
                             "upsampled back to full res so downstream is unaffected. 1.0 = full.")
    parser.add_argument("--sam3_compile", action="store_true",
                        help="torch.compile the SAM3 backbone/encoder. ~1.24x steady-state "
                             "(RTX 4090; more on bigger-shared-mem GPUs) but ~350 s one-time "
                             "warmup, so only worth it when the model stays resident across "
                             "many videos (dataset mode / --serve), never for a single --video. "
                             "Needs a linkable libcuda.so (else add CUDA .../lib/stubs to "
                             "LIBRARY_PATH).")
    parser.add_argument("--sam3_temporal_stride", type=int, default=1,
                        help="Segment only every N-th frame (SAM3 tracks the subset, prompts "
                             "spread over it) then nearest-upsample masks to all frames. ~Nx "
                             "faster while keeping the multi-prompt robustness; the arm barely "
                             "moves in a few frames so copied masks (+dilation) still cover it. "
                             "1 = every frame. 3 is a good speed/quality balance.")
    parser.add_argument("--continue_on_error", action="store_true")
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Dataset mode: skip a camera when masks already match the source frame count.",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Persistent-worker mode: build SAM3 once, then read one JSON job per line "
             "from stdin and segment it (writing a per-job '<done>' result file). Used by "
             "spaces.pipeline.stream --persistent_workers to amortise the 3.3 GB checkpoint load.",
    )
    apply_config(parser, "masking.obtain_mask")
    args = parser.parse_args()
    if not args.serve:
        if not (args.video or args.input_dir):
            parser.error("one of --video / --input_dir is required (unless --serve)")
        if not args.output_dir:
            parser.error("--output_dir is required (unless --serve)")
    return args


def _serve(args: argparse.Namespace) -> int:
    """Persistent SAM3 worker: load the model once, then process one JSON job per
    stdin line. Each job segments a single video with the resident model; the
    result code is written to ``job["done"]`` so the orchestrator never has to
    parse the (torch-noisy) stdout. ``{"cmd": "shutdown"}`` exits the loop."""
    build_sam3_model, _, _ = _load_pipeline()
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    autocast_ctx.__enter__()
    model = build_sam3_model(args.sam3_checkpoint, compile_model=getattr(args, "sam3_compile", False))
    try:
        while True:
            raw = sys.stdin.readline()
            if not raw:          # EOF
                break
            raw = raw.strip()
            if not raw:
                continue
            try:
                job = json.loads(raw)
            except Exception:
                continue
            if job.get("cmd") == "shutdown":
                break
            done = job.get("done")
            log_path = job.get("log") or os.devnull
            rc = 0
            try:
                with open(log_path, "a") as logf, \
                        contextlib.redirect_stdout(logf), contextlib.redirect_stderr(logf):
                    run_one(
                        source_path=Path(job["video"]).expanduser().resolve(),
                        output_dir=Path(job["output_dir"]).expanduser().resolve(),
                        checkpoint=args.sam3_checkpoint,
                        prompts=job.get("prompts") or ["robotic arm"],
                        prompt_frame=job.get("prompt_frame"),
                        prompt_every_n=job.get("prompt_every_n"),
                        frame_cache=job.get("frame_cache"),
                        model=model,
                        max_mask_gap=job.get("max_mask_gap", 2),
                        det_thresh=job.get("sam3_det_thresh", 0.6),
                        keep_top_k=job.get("sam3_keep_top_k", 0),
                        n_prompt_frames=job.get("sam3_prompt_frames", 3),
                        seg_downscale=getattr(args, "seg_downscale", 1.0),
                    )
            except Exception as exc:
                rc = 1
                with contextlib.suppress(Exception):
                    with open(log_path, "a") as logf:
                        logf.write(f"[sam3-serve] job {job.get('tag')} failed: {exc}\n")
            if done:
                Path(done).write_text(json.dumps({"rc": rc}))
    finally:
        del model
        autocast_ctx.__exit__(None, None, None)
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    return 0


def main() -> int:
    args = parse_args()
    if args.serve:
        return _serve(args)
    output_root = Path(args.output_dir).expanduser().resolve()
    records = []

    if args.video:
        # bf16 autocast: SAM3 is a bf16 model (fp16 raises "expected BFloat16 but
        # found Half"). Its add_prompt/propagate_in_video carry only
        # @inference_mode(), NOT @autocast — the bf16 decorators upstream are on
        # warm_up_compilation/forward (benchmark-only) — so the precision comes from
        # HERE. Measured ~1.19x vs fp32 at identical masks (IoU 1.000). The --serve
        # and dataset-mode paths below do the same.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            run_one(
                source_path=Path(args.video).expanduser().resolve(),
                output_dir=output_root,
                checkpoint=args.sam3_checkpoint,
                prompts=args.prompts,
                prompt_frame=args.sam3_prompt_frame,
                prompt_every_n=args.sam3_prompt_every_n,
                frame_cache=args.frame_cache,
                max_mask_gap=args.max_mask_gap,
                det_thresh=args.sam3_det_thresh,
                keep_top_k=args.sam3_keep_top_k,
                n_prompt_frames=args.sam3_prompt_frames,
                seg_downscale=args.seg_downscale,
                sam3_compile=args.sam3_compile,
                temporal_stride=args.sam3_temporal_stride,
            )
        print(f"Wrote masks under {output_root}")
        return 0

    input_root = Path(args.input_dir).expanduser().resolve()
    episodes = find_cei_episodes(input_root)
    failed = 0
    autocast_ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    autocast_ctx.__enter__()
    build_sam3_model, _, _ = _load_pipeline()
    model = build_sam3_model(args.sam3_checkpoint, compile_model=args.sam3_compile)
    det_by_cam = parse_camera_overrides(args.sam3_det_thresh_by_camera, float)
    pf_by_cam = parse_camera_overrides(args.sam3_prompt_frames_by_camera, int)
    ktk_by_cam = parse_camera_overrides(args.sam3_keep_top_k_by_camera, int)
    try:
        for episode_dir in episodes:
            rel = episode_dir.relative_to(input_root)
            for camera in args.cameras:
                video_path = camera_video_path(episode_dir, camera)
                # SAM3 writes <out_dir>/masks/*.png; layout.mask_dir already
                # includes that trailing "masks", so hand the segmenter its parent
                # -> <output_dir>/<ep>/<inner>/masks/<cam>/masks/  (same as the orchestrator).
                out_dir = layout.mask_dir(output_root, rel, camera).parent
                try:
                    if not video_path.is_file():
                        raise FileNotFoundError(video_path)
                    if args.skip_existing:
                        complete, reason = mask_output_complete(out_dir, video_path)
                        if complete:
                            print(f"[SKIP] {episode_dir} {camera}: {reason}")
                            records.append(
                                {
                                    "status": "SKIP",
                                    "episode": str(episode_dir),
                                    "camera": camera,
                                    "video": str(video_path),
                                    "mask_dir": str(out_dir / "masks"),
                                    "reason": reason,
                                }
                            )
                            continue
                        print(f"[RUN] {episode_dir} {camera}: {reason}")
                    cache = f"/tmp/sam3_cei_{episode_dir.name}_{camera}"
                    mask_dir, n_frames, fps = run_one(
                        source_path=video_path,
                        output_dir=out_dir,
                        checkpoint=args.sam3_checkpoint,
                        prompts=args.prompts,
                        prompt_frame=args.sam3_prompt_frame,
                        prompt_every_n=args.sam3_prompt_every_n,
                        frame_cache=cache,
                        model=model,
                        max_mask_gap=args.max_mask_gap,
                        det_thresh=det_by_cam.get(camera, args.sam3_det_thresh),
                        keep_top_k=ktk_by_cam.get(camera, args.sam3_keep_top_k),
                        n_prompt_frames=pf_by_cam.get(camera, args.sam3_prompt_frames),
                        seg_downscale=args.seg_downscale,
                        temporal_stride=args.sam3_temporal_stride,
                    )
                except Exception as exc:
                    failed += 1
                    print(f"[FAIL] {episode_dir} {camera}: {exc}")
                    records.append({"status": "FAIL", "episode": str(episode_dir), "camera": camera, "error": str(exc)})
                    if not args.continue_on_error:
                        raise
                else:
                    print(f"[OK] {episode_dir} {camera} -> {mask_dir}")
                    records.append(
                        {
                            "status": "OK",
                            "episode": str(episode_dir),
                            "camera": camera,
                            "video": str(video_path),
                            "mask_dir": str(mask_dir),
                            "frames": n_frames,
                            "fps": fps,
                        }
                    )
    finally:
        del model
        autocast_ctx.__exit__(None, None, None)
        torch.cuda.empty_cache()

    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "mask_dataset_summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump({"input_dir": str(input_root), "output_dir": str(output_root), "records": records}, f, indent=2)
        f.write("\n")
    print(f"Wrote dataset summary: {summary_path}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
