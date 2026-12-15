"""Write simulated demonstrations as CEI episodes.

The layout and the JSON are the ones ``spaces.dataset.droid2cei`` writes for real DROID
data, so every downstream SPACES stage reads a simulated episode exactly like a real one::

    <cei_root>/<ep>/<ep>/<ep>.json        cei_droid_episode v2: joint_positions (7),
                                          gripper_position (measured, 0 open .. 1 closed),
                                          qpos (8), task_instruction
    <cei_root>/<ep>/<ep>/ext1.mp4 ext2.mp4 wrist1.mp4
    <cei_root>/<cam>_ext_param/extrinsic.json      exact camera poses (the fitter's format)

Simulation also knows what the pipeline has to estimate, and records it beside the
episode for ablations (``_gt/`` holds no JSON, so no SPACES tool mistakes it for data)::

    <cei_root>/<ep>/<ep>/_gt/<cam>/masks/00000.png   exact robot masks (SAM 3's job)
    <cei_root>/<ep>/<ep>/_gt/<cam>/background.mp4    the scene without the robot
                                                     (ProPainter's job)

An episode is written to a hidden staging directory and renamed into place when complete,
so an interrupted run never leaves a half-written episode that looks finished.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np

VIDEO_FILES = {"ext1": "ext1.mp4", "ext2": "ext2.mp4", "wrist": "wrist1.mp4"}


class VideoWriter:
    """RGB frames -> H.264 mp4 through an ffmpeg pipe."""

    def __init__(self, path: Path, width: int, height: int, fps: float, *, crf: int = 17):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.size = (int(width), int(height))
        self.n = 0
        cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", f"{fps:g}", "-i", "-",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", str(crf),
               "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, rgb: np.ndarray) -> None:
        if rgb.shape[:2] != (self.size[1], self.size[0]):
            raise ValueError(f"frame {rgb.shape} does not match {self.size}")
        self.proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())
        self.n += 1

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited {rc} writing {self.path}")

    def kill(self) -> None:
        try:
            self.proc.kill()
        except Exception:                                            # noqa: BLE001
            pass


class EpisodeWriter:
    def __init__(self, cei_root: Path, name: str, scene, *, write_gt: bool = True,
                 exterior: tuple[str, ...] = ("ext1", "ext2")):
        self.root = Path(cei_root)
        self.name = name
        self.scene = scene
        self.write_gt = bool(write_gt)
        self.exterior = tuple(exterior)
        self.cams = (*self.exterior, *(["wrist"] if "wrist" in scene.cam_ids else []))
        self.master_camera = "wrist"
        self.final_dir = self.root / name / name
        self.stage = self.root / ".staging" / f"{name}.{os.getpid()}"
        if self.stage.exists():
            shutil.rmtree(self.stage)
        self.ep_dir = self.stage / name / name
        self.ep_dir.mkdir(parents=True)
        fps = float(scene.control_hz)
        w, h = scene.width, scene.height
        self.videos = {c: VideoWriter(self.ep_dir / VIDEO_FILES[c], w, h, fps) for c in self.cams}
        self.bg = ({c: VideoWriter(self.ep_dir / "_gt" / c / "background.mp4", w, h, fps)
                    for c in self.exterior} if self.write_gt else {})
        self.frames: list[dict] = []

    def add(self, state: np.ndarray, target: np.ndarray | None) -> None:
        """Record the CURRENT observation (call before stepping towards ``target``)."""
        import cv2

        sc = self.scene
        i = len(self.frames)
        for c in self.cams:
            self.videos[c].write(sc.render(c))
        if self.write_gt:
            for c in self.exterior:
                self.bg[c].write(sc.render(c, hide_robot=True))
                mdir = self.ep_dir / "_gt" / c / "masks"
                mdir.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(mdir / f"{i:05d}.png"),
                            sc.render_robot_mask(c).astype(np.uint8) * 255)
        self.frames.append(self.frame_record(i, state, target))

    def frame_record(self, i: int, state: np.ndarray, target: np.ndarray | None) -> dict:
        """Frame ``i``'s JSON record: DROID's fields for the Franka (7 arm joints + gripper)."""
        ts = int(round(i * 1000.0 / self.scene.control_hz))
        fr = {
            "frame_index": i,
            "master_timestamp": ts,
            "action_index": i,
            "action_timestamp": ts,
            "action_delta_ms": 0,
            "joint_positions": [float(v) for v in state[:7]],
            "gripper_position": float(state[7]),
            "qpos": [float(v) for v in state],
        }
        if target is not None:
            fr["action_joint_targets"] = [float(v) for v in target[:7]]
            fr["action_gripper_command"] = float(target[7])
        return fr

    def layout_fields(self) -> dict:
        """Top-level fields describing ``qpos`` (DROID's layout for the Franka)."""
        return {
            "joint_positions_dim": 7,
            "gripper_position_dim": 1,
            "qpos_dim": 8,
            "qpos_layout": ["joint_positions[0:7]", "gripper_position"],
            "gripper_index_in_qpos": 7,
        }

    def _camera_block(self) -> dict:
        sc = self.scene
        out = {}
        for c in self.cams:
            k = sc.camera_intrinsics(c)
            rec = {
                "file": VIDEO_FILES[c],
                "source": "spaces.sim render",
                "output_size": {"width": sc.width, "height": sc.height},
                "output_num_frames": len(self.frames),
                "intrinsics": {"available": True, "source": "simulator", **k},
            }
            if c in self.exterior:
                rec["T_cam_in_urdf_root"] = sc.camera_T_in_root(c).tolist()
            out[c] = rec
        return out

    def finish(self, sim_meta: dict) -> Path:
        for v in (*self.videos.values(), *self.bg.values()):
            v.close()
        if self.write_gt:
            for c in self.exterior:
                (self.ep_dir / "_gt" / c / "mask_summary.txt").write_text(
                    f"source: simulator segmentation (robot geoms)\nframes: {len(self.frames)}\n"
                    f"fps: {self.scene.control_hz}\n")
        payload = {
            "format": "cei_droid_episode",
            "version": 2,
            "episode_name": self.name,
            "num_frames": len(self.frames),
            "fps": float(self.scene.control_hz),
            "master_camera": self.master_camera,
            "master_timestamp_source": "simulation clock (ms from episode start)",
            "max_time_delta_ms": 0,
            "alignment_policy": "simulation: every camera rendered at the control step",
            "cameras": self._camera_block(),
            **self.layout_fields(),
            "task_instruction": self.scene.task.prompt,
            "sim": sim_meta,
            "frames": self.frames,
        }
        (self.ep_dir / f"{self.name}.json").write_text(json.dumps(payload, indent=1))
        dst_outer = self.root / self.name
        if dst_outer.exists():
            shutil.rmtree(dst_outer)
        os.replace(self.stage / self.name, dst_outer)
        shutil.rmtree(self.stage, ignore_errors=True)
        return self.final_dir / f"{self.name}.json"

    def abort(self) -> None:
        for v in (*self.videos.values(), *self.bg.values()):
            v.kill()
        shutil.rmtree(self.stage, ignore_errors=True)


def write_shared_extrinsics(cei_root: Path, scene, cameras=("ext1", "ext2"), *,
                            root_link: str | None = None) -> list[Path]:
    """``<cei_root>/<cam>_ext_param/extrinsic.json`` -- the dataset-level camera poses.
    ``root_link`` replaces the record's ``urdf_root_link`` (the Franka's) for another robot."""
    out = []
    for c in cameras:
        p = Path(cei_root) / f"{c}_ext_param" / "extrinsic.json"
        rec = scene.extrinsic_record(c)
        if root_link:
            rec["urdf_root_link"] = root_link
        if p.is_file():
            old = json.loads(p.read_text())
            if not np.allclose(np.asarray(old["T_cam_in_urdf_root"]),
                               np.asarray(rec["T_cam_in_urdf_root"]), atol=1e-6):
                raise SystemExit(f"FATAL: {p} holds a different camera pose -- this root was "
                                 f"collected with another camera layout")
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rec, indent=1))
        out.append(p)
    return out
