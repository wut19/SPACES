"""
Shared debug-overlay video renderer for the extrinsic estimators.

Projects the URDF (driven by per-frame joints) with a candidate
``T_cam_in_root`` and composites the silhouette over every frame, so the whole
episode can be eyeballed for alignment quality. Used by both
``spaces.extrinsic.fit_extrinsic`` (mask-space background — the generic solver has
no RGB) and ``spaces.fitting.fit_cei`` (RGB background — richer, from the CEI video).

Colour convention: **red** = projected URDF silhouette; **green** = GT mask that
the projection does not cover.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .camera import Intrinsics, project_points_numpy
from .kinematics import build_fk_plan, forward_kinematics, transform_points_to_root
from .renderer import splat_points_hard


def render_overlay_video(
    out_path: str | Path,
    *,
    model,
    joint_name_to_idx: dict,
    joints_all: np.ndarray,
    T_cam_in_root: np.ndarray,
    intr: Intrinsics,
    frames=None,
    masks=None,
    fps: float = 30.0,
    device: str = "cpu",
    dilate_radius: int = 2,
) -> str | None:
    """Write an overlay ``.mp4`` at ``out_path`` and return its path (or None).

    Parameters
    ----------
    model, joint_name_to_idx : parsed URDF (with sampled link points) + joint map.
    joints_all : (N, J) per-frame joint values.
    T_cam_in_root : (4, 4) extrinsic to visualise.
    intr : pinhole intrinsics (defines the output W×H).
    frames : optional list of RGB uint8 frames (background). If None, the GT
             mask (dim grey) is used, else black.
    masks  : optional list of per-frame binary masks (drawn green where the
             projection misses them).
    """
    import cv2

    joints_all = np.asarray(joints_all, dtype=np.float32)
    n = len(joints_all)
    if frames is not None:
        n = min(n, len(frames))
    if masks is not None:
        n = min(n, len(masks))
    if n == 0:
        return None

    H, W = int(intr.height), int(intr.width)
    plan = build_fk_plan(model, joint_name_to_idx, device=device)
    T = np.asarray(T_cam_in_root, dtype=np.float32)

    # H.264, because this video is watched in the browser: the dashboard's review
    # panel plays it in a <video> element, and no browser decodes the mp4v
    # (MPEG-4 part 2) that cv2.VideoWriter produces by default — the player just
    # sits there black. +faststart puts the moov atom first so it starts playing
    # before the whole file has arrived. cv2 remains the fallback when ffmpeg is
    # missing (the file is then only usable in a desktop player).
    vw = _VideoOut(out_path, W, H, float(fps))
    if not vw.ok:
        return None
    try:
        for i in range(n):
            q = torch.tensor(joints_all[i:i + 1], dtype=torch.float32, device=device)
            with torch.no_grad():
                tf = forward_kinematics(plan, q)
                pts = transform_points_to_root(plan, tf).cpu().numpy()[0]
            uv, in_front = project_points_numpy(pts, T, intr)
            pred = splat_points_hard(uv, in_front, H, W, dilate_radius=dilate_radius)
            pm = pred.astype(bool)

            if frames is not None:
                bg = np.ascontiguousarray(frames[i]).astype(np.uint8)
                if bg.shape[:2] != (H, W):
                    bg = cv2.resize(bg, (W, H))
                if bg.ndim == 2:
                    bg = np.stack([bg] * 3, axis=-1)
            elif masks is not None:
                gm0 = (np.asarray(masks[i]) > 0).astype(np.uint8) * 90
                bg = np.stack([gm0] * 3, axis=-1)
            else:
                bg = np.zeros((H, W, 3), np.uint8)

            bg[pm] = (0.45 * bg[pm] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)  # red = pred (RGB)
            if masks is not None and i < len(masks):
                gm = np.asarray(masks[i]) > 0
                if gm.shape != (H, W):
                    gm = cv2.resize(gm.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST) > 0
                sel = gm & ~pm
                bg[sel] = (0.5 * bg[sel] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)  # green = GT uncovered

            vw.write(cv2.cvtColor(bg, cv2.COLOR_RGB2BGR))
    finally:
        vw.release()
    return str(out_path)


class _VideoOut:
    """BGR frame sink: ffmpeg/H.264 when available, else cv2/mp4v."""

    def __init__(self, path, width: int, height: int, fps: float):
        import shutil
        import subprocess

        import cv2

        self.path = str(path)
        self.proc = None
        self.vw = None
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        exe = shutil.which("ffmpeg")
        if exe:
            self.proc = subprocess.Popen(
                [exe, "-y", "-loglevel", "error",
                 "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{width}x{height}", "-r", f"{fps:g}", "-i", "-",
                 "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", self.path],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE)
            self.ok = True
            return
        self.vw = cv2.VideoWriter(self.path, cv2.VideoWriter_fourcc(*"mp4v"),
                                  float(fps), (width, height))
        self.ok = bool(self.vw.isOpened())
        if self.ok:
            print("[overlay] ffmpeg not found — writing mp4v, which browsers "
                  "cannot play (the dashboard review panel will stay blank)")

    def write(self, frame_bgr) -> None:   # noqa: D401
        if self.proc is not None:
            try:
                self.proc.stdin.write(np.ascontiguousarray(frame_bgr).tobytes())
            except (BrokenPipeError, OSError):
                self.ok = False
        elif self.vw is not None:
            self.vw.write(frame_bgr)

    def release(self) -> None:
        if self.proc is not None:
            try:
                self.proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            rc = self.proc.wait()
            if rc != 0:
                err = (self.proc.stderr.read() or b"").decode(errors="replace")
                print(f"[overlay] ffmpeg failed (rc={rc}): {err.strip()[:300]}")
            self.proc = None
        if self.vw is not None:
            self.vw.release()
            self.vw = None
