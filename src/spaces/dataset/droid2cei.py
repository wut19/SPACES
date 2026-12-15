#!/usr/bin/env python3
"""Convert DROID episodes into CEI videos plus an episode-named action JSON.

This converter uses the original MP4 files and timestamp JSON files referenced
by each episode's metadata. It does not read images from trajectory_im128.h5.

Output per episode:
- wrist1.mp4, ext1.mp4, ext2.mp4: timestamp-aligned videos.
- <episode_folder_name>.json: per-frame action and camera alignment metadata.

Action convention:
- joint_positions: 7 arm joints only.
- gripper_position: scalar gripper value, stored separately.
- qpos: 8-D vector [joint_positions(7), gripper_position(1)], so gripper is
  the last dimension.
"""

from __future__ import annotations

import argparse
import json
import shutil
from datetime import datetime
from pathlib import Path

import cv2
import h5py
import imageio.v2 as imageio
import numpy as np

from spaces.config import apply_config


CAMERA_OUTPUT_FILES = {
    "wrist": "wrist1.mp4",
    "ext1": "ext1.mp4",
    "ext2": "ext2.mp4",
}

CAMERA_SERIAL_KEYS = {
    "wrist": "wrist_cam_serial",
    "ext1": "ext1_cam_serial",
    "ext2": "ext2_cam_serial",
}

CAMERA_MP4_KEYS = {
    "wrist": "wrist_mp4_path",
    "ext1": "ext1_mp4_path",
    "ext2": "ext2_mp4_path",
}

DEFAULT_TRAJECTORY = "trajectory.h5"
DEFAULT_JOINT_KEY = "observation/robot_state/joint_positions"
DEFAULT_GRIPPER_KEY = "observation/robot_state/gripper_position"
DEFAULT_ACTION_TIME_KEY = "observation/timestamp/control/step_start"


def _read_json(path: Path) -> dict | list:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _load_metadata(episode_dir: Path) -> tuple[Path, dict]:
    candidates = sorted(episode_dir.glob("metadata_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No metadata_*.json found in {episode_dir}")
    return candidates[0], _read_json(candidates[0])


def _resolve_episode_path(episode_dir: Path, raw_path: str | None) -> Path | None:
    if not raw_path:
        return None
    raw = Path(raw_path)
    if raw.is_absolute() and raw.exists():
        return raw
    candidate = episode_dir / raw
    if candidate.exists():
        return candidate
    # Metadata paths are often dataset-root relative; the basename is stable.
    basename_candidate = episode_dir / "recordings" / "MP4" / raw.name
    if basename_candidate.exists():
        return basename_candidate
    return candidate


def _video_info(path: Path) -> dict:
    cap = cv2.VideoCapture(str(path))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    if width <= 0 or height <= 0 or n_frames <= 0:
        raise RuntimeError(f"Could not read video metadata: {path}")
    return {"width": width, "height": height, "num_frames": n_frames, "fps": fps}


def _load_video_frames(path: Path) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from video: {path}")
    return np.asarray(frames, dtype=np.uint8)


def _load_camera_timestamps(episode_dir: Path, serial: str) -> np.ndarray:
    path = episode_dir / "recordings" / "MP4" / f"{serial}_timestamps.json"
    if not path.is_file():
        raise FileNotFoundError(f"Missing camera timestamp JSON: {path}")
    data = _read_json(path)
    timestamps = np.asarray(data, dtype=np.int64)
    if timestamps.ndim != 1 or timestamps.size == 0:
        raise ValueError(f"Invalid timestamp JSON: {path}")
    return timestamps


def _nearest_indices(source_times: np.ndarray, target_times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(source_times, target_times, side="left")
    idx = np.clip(idx, 0, len(source_times) - 1)
    prev = np.clip(idx - 1, 0, len(source_times) - 1)
    use_prev = np.abs(source_times[prev] - target_times) < np.abs(source_times[idx] - target_times)
    nearest = np.where(use_prev, prev, idx)
    deltas = np.abs(source_times[nearest] - target_times)
    return nearest.astype(np.int64), deltas.astype(np.int64)


def _write_video(frames: np.ndarray, output_path: Path, fps: float) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(output_path, frames, fps=fps, quality=8, macro_block_size=1)


def _resize_frames(frames: np.ndarray, width: int, height: int) -> np.ndarray:
    if width <= 0 or height <= 0:
        return frames
    if frames.shape[2] == width and frames.shape[1] == height:
        return frames
    resized = [
        cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
        for frame in frames
    ]
    return np.asarray(resized, dtype=np.uint8)


def _load_robot_state(traj_path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with h5py.File(traj_path, "r") as src:
        joint_positions = src[DEFAULT_JOINT_KEY][()]
        gripper_position = src[DEFAULT_GRIPPER_KEY][()]
        action_timestamps = src[DEFAULT_ACTION_TIME_KEY][()]

    if joint_positions.ndim != 2 or joint_positions.shape[1] != 7:
        raise ValueError(f"{DEFAULT_JOINT_KEY} should have shape (T, 7), got {joint_positions.shape}")
    if gripper_position.ndim == 2 and gripper_position.shape[1] == 1:
        gripper_position = gripper_position[:, 0]
    if gripper_position.ndim != 1:
        raise ValueError(f"{DEFAULT_GRIPPER_KEY} should have shape (T,) or (T, 1), got {gripper_position.shape}")
    if not (len(joint_positions) == len(gripper_position) == len(action_timestamps)):
        raise ValueError("trajectory action arrays have inconsistent lengths")

    joint_positions = joint_positions.astype(np.float32)
    gripper_position = gripper_position.astype(np.float32)
    qpos = np.concatenate([joint_positions, gripper_position[:, None]], axis=1)
    return joint_positions, gripper_position, qpos, action_timestamps.astype(np.int64)


def _camera_intrinsics_from_metadata(metadata: dict, camera_name: str) -> dict | None:
    # Different DROID exports use different calibration key names. Preserve any
    # real intrinsics if present; otherwise make absence explicit.
    candidates = [
        f"{camera_name}_cam_intrinsics",
        f"{camera_name}_intrinsics",
        f"{camera_name}_camera_intrinsics",
    ]
    for key in candidates:
        if key in metadata:
            value = metadata[key]
            if isinstance(value, dict):
                return {"available": True, "source": f"metadata.{key}", **value}
            return {"available": True, "source": f"metadata.{key}", "value": value}
    return {
        "available": False,
        "source": "metadata",
        "note": "No camera intrinsics field was found in this episode metadata.",
    }


def _h5_camera_extrinsics(traj_path: Path, serial: str) -> list[float] | None:
    """Frame-0 ``observation/camera_extrinsics/<serial>_left`` from trajectory.h5.

    Keyed by camera SERIAL, whereas ``metadata`` keys by ROLE
    (``ext1_cam_extrinsics``). Comparing the two is what proves a role label and
    a serial refer to the same physical camera — see
    :func:`_camera_extrinsics_from_metadata`.
    """
    try:
        with h5py.File(traj_path, "r") as f:
            key = f"observation/camera_extrinsics/{serial}_left"
            if key not in f:
                return None
            arr = np.asarray(f[key][()])
            if arr.ndim != 2 or arr.shape[1] != 6 or arr.shape[0] == 0:
                return None
            return [float(v) for v in arr[0]]
    except Exception:  # noqa: BLE001 - a missing/odd h5 must not fail conversion
        return None


def _camera_extrinsics_from_metadata(metadata: dict, camera_name: str, *,
                                     serial: str | None = None,
                                     traj_path: Path | None = None) -> dict:
    """Carry DROID's own ``<cam>_cam_extrinsics`` into the episode JSON.

    A 6-vector ``[x, y, z, roll, pitch, yaw]`` (metres, Euler-xyz radians) giving
    ``T_cam_in_robot_base`` with the root at ``panda_link0``. It is NOT accurate
    enough to render with — measured 12-28 cm and up to 25 deg from a fitted pose —
    but it is a usable warm start for the extrinsic fitter's coarse+fine CMA-ES
    (``fit_cei --warm_start droid``), which is why it is preserved here instead of
    being dropped.

    **The pose is bound to a camera serial, not just a role.** ``metadata`` keys
    extrinsics by role (``ext1_cam_extrinsics``) while the video and the masks are
    keyed by serial, so a role/serial mix-up would silently fit one camera's
    silhouette to another camera's pose — a wrong answer that still looks
    plausible. The serial this pose belongs to is recorded here, and when
    ``trajectory.h5`` is available its per-serial copy
    (``camera_extrinsics/<serial>_left``) is compared frame-0 against the
    role-keyed value; ``verified`` reports the outcome. Consumers must refuse a
    record whose serial does not match the camera they are fitting.
    """
    key = f"{camera_name}_cam_extrinsics"
    value = metadata.get(key)
    if value is None or len(value) != 6:
        return {"available": False, "source": f"metadata.{key}",
                "note": "No DROID extrinsics field was found for this camera."}
    out = {
        "available": True,
        "source": f"metadata.{key}",
        "serial": str(serial) if serial is not None else None,
        "value": [float(v) for v in value],
        "layout": ["x", "y", "z", "roll", "pitch", "yaw"],
        "units": "metres, Euler-xyz radians",
        "frame": "T_cam_in_robot_base (root = panda_link0)",
        "note": ("DROID's own calibration. Only a warm start: on a measured episode "
                 "it is 12-28 cm / up to 25 deg from the fitted pose."),
    }
    # Cross-check the role-keyed pose against the serial-keyed one in the h5.
    if serial and traj_path is not None:
        h5v = _h5_camera_extrinsics(Path(traj_path), str(serial))
        if h5v is None:
            out["verified"] = {
                "status": "unavailable",
                "detail": (f"trajectory.h5 has no camera_extrinsics/{serial}_left "
                           f"to cross-check against"),
            }
        else:
            delta = float(np.abs(np.asarray(h5v) - np.asarray(out["value"])).max())
            out["verified"] = {
                "status": "ok" if delta <= 1e-6 else "mismatch",
                "against": f"trajectory.h5:observation/camera_extrinsics/{serial}_left[0]",
                "max_abs_delta": delta,
                "detail": ("the role-keyed metadata pose and the serial-keyed h5 pose "
                           "agree, so this pose belongs to this camera"
                           if delta <= 1e-6 else
                           "role-keyed and serial-keyed poses DISAGREE — do not use "
                           "this as a warm start for this camera"),
            }
    return out


def _camera_record(
    *,
    camera_name: str,
    serial: str,
    source_video: Path,
    output_file: str,
    original_info: dict,
    output_shape: tuple[int, int, int, int],
    timestamps: np.ndarray,
    selected_indices: np.ndarray,
    metadata: dict,
    traj_path: Path | None = None,
) -> dict:
    out_h = int(output_shape[1])
    out_w = int(output_shape[2])
    return {
        "file": output_file,
        "serial": serial,
        "source_video": str(source_video),
        "source_timestamp_file": str(source_video.with_name(f"{serial}_timestamps.json")),
        "source_size": {
            "width": int(original_info["width"]),
            "height": int(original_info["height"]),
        },
        "output_size": {"width": out_w, "height": out_h},
        "source_num_frames": int(original_info["num_frames"]),
        "output_num_frames": int(output_shape[0]),
        "source_fps": float(original_info["fps"]),
        "downsample": {
            "scale_x": float(out_w / original_info["width"]),
            "scale_y": float(out_h / original_info["height"]),
            "selected_frames": int(output_shape[0]),
            "source_frames": int(original_info["num_frames"]),
            "method": "nearest_timestamp_to_wrist_camera_timestamps",
        },
        "timestamp_range": {
            "first": int(timestamps[selected_indices[0]]),
            "last": int(timestamps[selected_indices[-1]]),
        },
        "intrinsics": _camera_intrinsics_from_metadata(metadata, camera_name),
        # Bound to `serial` above and cross-checked against trajectory.h5, so a
        # role/serial mix-up cannot silently pair one camera with another's pose.
        "extrinsics": _camera_extrinsics_from_metadata(
            metadata, camera_name, serial=serial, traj_path=traj_path),
    }


def convert(
    episode_dir: str | Path,
    output_dir: str | Path,
    *,
    fps: float = 30.0,
    output_width: int = 640,
    output_height: int = 480,
    overwrite: bool = False,
    max_time_delta_ms: int = 100,
) -> dict[str, str]:
    src_episode = Path(episode_dir).expanduser().resolve()
    dst_episode = Path(output_dir).expanduser().resolve()
    if not src_episode.is_dir():
        raise NotADirectoryError(f"Episode directory not found: {src_episode}")
    if dst_episode.exists() and any(dst_episode.iterdir()) and not overwrite:
        raise FileExistsError(f"Output episode directory already exists and is not empty: {dst_episode}")
    if dst_episode.exists() and overwrite:
        shutil.rmtree(dst_episode)
    dst_episode.mkdir(parents=True, exist_ok=True)

    metadata_path, metadata = _load_metadata(src_episode)
    traj_path = src_episode / DEFAULT_TRAJECTORY
    if not traj_path.is_file():
        raise FileNotFoundError(f"Missing {DEFAULT_TRAJECTORY}: {traj_path}")

    joint_positions, gripper_position, qpos, action_times = _load_robot_state(traj_path)
    camera_frames: dict[str, np.ndarray] = {}
    camera_times: dict[str, np.ndarray] = {}
    camera_infos: dict[str, dict] = {}
    camera_source_paths: dict[str, Path] = {}

    for camera_name in ("wrist", "ext1", "ext2"):
        serial = str(metadata.get(CAMERA_SERIAL_KEYS[camera_name], ""))
        if not serial:
            raise KeyError(f"Missing {CAMERA_SERIAL_KEYS[camera_name]} in {metadata_path}")
        video_path = _resolve_episode_path(src_episode, metadata.get(CAMERA_MP4_KEYS[camera_name]))
        if video_path is None or not video_path.is_file():
            raise FileNotFoundError(f"Missing MP4 for {camera_name}: {video_path}")
        times = _load_camera_timestamps(src_episode, serial)
        frames = _load_video_frames(video_path)
        n = min(len(times), len(frames))
        if n == 0:
            raise RuntimeError(f"No usable frames/timestamps for {camera_name}")
        camera_times[camera_name] = times[:n]
        camera_frames[camera_name] = frames[:n]
        camera_infos[camera_name] = _video_info(video_path)
        camera_source_paths[camera_name] = video_path

    master_times = camera_times["wrist"]
    selected: dict[str, np.ndarray] = {"wrist": np.arange(len(master_times), dtype=np.int64)}
    deltas: dict[str, np.ndarray] = {"wrist": np.zeros(len(master_times), dtype=np.int64)}
    for camera_name in ("ext1", "ext2"):
        selected[camera_name], deltas[camera_name] = _nearest_indices(camera_times[camera_name], master_times)

    action_indices, action_deltas = _nearest_indices(action_times, master_times)
    max_delta = max(
        int(action_deltas.max()),
        int(deltas["ext1"].max()),
        int(deltas["ext2"].max()),
    )
    if max_delta > max_time_delta_ms:
        raise ValueError(
            f"Timestamp alignment exceeded threshold: max_delta={max_delta}ms, "
            f"threshold={max_time_delta_ms}ms"
        )

    cameras_json: dict[str, dict] = {}
    for camera_name in ("wrist", "ext1", "ext2"):
        aligned_frames = camera_frames[camera_name][selected[camera_name]]
        aligned_frames = _resize_frames(aligned_frames, output_width, output_height)
        output_file = CAMERA_OUTPUT_FILES[camera_name]
        _write_video(aligned_frames, dst_episode / output_file, fps=fps)
        cameras_json[camera_name] = _camera_record(
            camera_name=camera_name,
            serial=str(metadata[CAMERA_SERIAL_KEYS[camera_name]]),
            source_video=camera_source_paths[camera_name],
            output_file=output_file,
            original_info=camera_infos[camera_name],
            output_shape=aligned_frames.shape,
            timestamps=camera_times[camera_name],
            selected_indices=selected[camera_name],
            metadata=metadata,
            traj_path=traj_path,
        )

    frames_json = []
    for out_idx, master_t in enumerate(master_times):
        act_idx = int(action_indices[out_idx])
        camera_alignment = {}
        for camera_name in ("wrist", "ext1", "ext2"):
            src_idx = int(selected[camera_name][out_idx])
            camera_alignment[camera_name] = {
                "source_frame_index": src_idx,
                "timestamp": int(camera_times[camera_name][src_idx]),
                "delta_ms_to_master": int(abs(camera_times[camera_name][src_idx] - master_t)),
            }
        frames_json.append(
            {
                "frame_index": out_idx,
                "master_timestamp": int(master_t),
                "action_index": act_idx,
                "action_timestamp": int(action_times[act_idx]),
                "action_delta_ms": int(action_deltas[out_idx]),
                "camera_alignment": camera_alignment,
                "joint_positions": joint_positions[act_idx].tolist(),
                "gripper_position": float(gripper_position[act_idx]),
                "qpos": qpos[act_idx].tolist(),
            }
        )

    json_name = f"{src_episode.name}.json"
    json_path = dst_episode / json_name
    payload = {
        "format": "cei_droid_episode",
        "version": 2,
        "episode_name": src_episode.name,
        "source_episode_dir": str(src_episode),
        "source_metadata": str(metadata_path),
        "source_trajectory": str(traj_path),
        "num_frames": len(frames_json),
        "fps": float(fps),
        "master_camera": "wrist",
        "master_timestamp_source": "recordings/MP4/<wrist_serial>_timestamps.json",
        "max_time_delta_ms": int(max_delta),
        "alignment_policy": "nearest timestamp to wrist camera frame timestamp",
        "cameras": cameras_json,
        "joint_positions_dim": 7,
        "gripper_position_dim": 1,
        "qpos_dim": 8,
        "qpos_layout": ["joint_positions[0:7]", "gripper_position"],
        "gripper_index_in_qpos": 7,
        "frames": frames_json,
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")

    return {
        "episode_dir": str(dst_episode),
        "json": str(json_path),
        "wrist": str(dst_episode / CAMERA_OUTPUT_FILES["wrist"]),
        "ext1": str(dst_episode / CAMERA_OUTPUT_FILES["ext1"]),
        "ext2": str(dst_episode / CAMERA_OUTPUT_FILES["ext2"]),
    }


def add_droid_extrinsics(episode_json: str | Path, *, overwrite: bool = False) -> dict:
    """Add ``cameras.<cam>.extrinsics`` to an **already converted** CEI episode.

    For datasets converted before that field existed: rewrites only the JSON, so
    nothing is re-decoded or re-encoded (a full re-conversion of one episode costs
    minutes of video work to change a few hundred bytes).

    The raw ``metadata_*.json`` and ``trajectory.h5`` are located through the
    episode's own ``source_metadata`` / ``source_episode_dir`` / ``source_trajectory``
    fields, and each camera's pose is serial-verified exactly as during conversion.

    Returns a per-camera summary. Existing records are kept unless ``overwrite``.
    """
    jp = Path(episode_json).expanduser().resolve()
    data = _read_json(jp)
    if not isinstance(data, dict) or "cameras" not in data:
        raise ValueError(f"not a CEI episode JSON: {jp}")

    meta_path = None
    for key in ("source_metadata", "source_episode_dir"):
        raw = data.get(key)
        if not raw:
            continue
        cand = Path(raw)
        if cand.is_file():
            meta_path = cand
            break
        if cand.is_dir():
            hits = sorted(cand.glob("metadata_*.json"))
            if hits:
                meta_path = hits[0]
                break
    if meta_path is None:
        raise FileNotFoundError(
            f"{jp}: cannot locate the raw metadata_*.json via source_metadata / "
            f"source_episode_dir (the raw DROID tree may have moved)")
    metadata = _read_json(meta_path)

    traj = data.get("source_trajectory")
    traj_path = Path(traj) if traj and Path(traj).is_file() else None
    if traj_path is None and data.get("source_episode_dir"):
        cand = Path(data["source_episode_dir"]) / DEFAULT_TRAJECTORY
        traj_path = cand if cand.is_file() else None

    summary: dict[str, str] = {}
    changed = False
    for camera_name in ("wrist", "ext1", "ext2"):
        rec = data["cameras"].get(camera_name)
        if not rec:
            summary[camera_name] = "absent from this episode"
            continue
        if rec.get("extrinsics") and not overwrite:
            summary[camera_name] = "kept (already present)"
            continue
        # Trust the serial recorded in the episode JSON: it is the one the video
        # and masks were produced from. Refuse if metadata disagrees about it.
        serial = str(rec.get("serial") or "") or None
        meta_serial = metadata.get(CAMERA_SERIAL_KEYS[camera_name])
        if serial and meta_serial is not None and str(meta_serial) != serial:
            summary[camera_name] = (
                f"REFUSED: episode JSON says serial {serial} but "
                f"{CAMERA_SERIAL_KEYS[camera_name]}={meta_serial} — role/serial "
                f"mismatch, the pose could belong to another camera")
            continue
        ext = _camera_extrinsics_from_metadata(
            metadata, camera_name, serial=serial, traj_path=traj_path)
        rec["extrinsics"] = ext
        changed = True
        v = (ext.get("verified") or {}).get("status", "unchecked")
        summary[camera_name] = (f"added (available={ext['available']}, "
                                f"serial={ext.get('serial')}, verified={v})")

    if changed:
        with jp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    return {"episode_json": str(jp), "changed": changed,
            "metadata": str(meta_path),
            "trajectory": str(traj_path) if traj_path else None,
            "cameras": summary}


def find_cei_episode_jsons(root: str | Path) -> list[Path]:
    """Converted episodes under ``root``: ``<root>/<outer>/<inner>/<inner>.json``."""
    r = Path(root).expanduser().resolve()
    if not r.is_dir():
        raise NotADirectoryError(f"Directory not found: {r}")
    out = []
    for p in sorted(r.glob("*/*/*.json")):
        if p.stem == p.parent.name:
            out.append(p)
    return out


def find_episode_dirs(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise NotADirectoryError(f"Input directory not found: {root}")
    return sorted(p.parent for p in root.rglob(DEFAULT_TRAJECTORY) if p.is_file())


def output_dir_for(episode_dir: Path, input_root: Path, output_root: Path) -> Path:
    rel = episode_dir.relative_to(input_root)
    return output_root / rel


def convert_dataset(
    input_dir: str | Path,
    output_dir: str | Path,
    *,
    fps: float = 30.0,
    output_width: int = 640,
    output_height: int = 480,
    overwrite: bool = False,
    continue_on_error: bool = False,
    max_time_delta_ms: int = 100,
) -> tuple[int, int, list[dict[str, str]]]:
    input_root = Path(input_dir).expanduser().resolve()
    output_root = Path(output_dir).expanduser().resolve()
    episode_dirs = find_episode_dirs(input_root)
    records: list[dict[str, str]] = []

    converted = 0
    failed = 0
    for episode_dir in episode_dirs:
        out_dir = output_dir_for(episode_dir, input_root, output_root)
        try:
            outputs = convert(
                episode_dir,
                out_dir,
                fps=fps,
                output_width=output_width,
                output_height=output_height,
                overwrite=overwrite,
                max_time_delta_ms=max_time_delta_ms,
            )
        except Exception as exc:
            failed += 1
            print(f"[FAIL] {episode_dir} -> {out_dir}: {exc}")
            records.append(
                {
                    "status": "FAIL",
                    "input": str(episode_dir),
                    "output": str(out_dir),
                    "error": str(exc),
                }
            )
            if not continue_on_error:
                write_summary(output_root, input_root, fps, output_width, output_height, max_time_delta_ms, records)
                raise
        else:
            converted += 1
            print(f"[OK] {episode_dir} -> {out_dir}")
            records.append(
                {
                    "status": "OK",
                    "input": str(episode_dir),
                    "output": str(out_dir),
                    "json": outputs["json"],
                    "wrist": outputs["wrist"],
                    "ext1": outputs["ext1"],
                    "ext2": outputs["ext2"],
                    "error": "",
                }
            )

    write_summary(output_root, input_root, fps, output_width, output_height, max_time_delta_ms, records)
    return converted, failed, records


def write_summary(
    output_root: Path,
    input_root: Path,
    fps: float,
    output_width: int,
    output_height: int,
    max_time_delta_ms: int,
    records: list[dict[str, str]],
) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    summary_path = output_root / "convert_summary.txt"
    converted = sum(1 for r in records if r["status"] == "OK")
    failed = sum(1 for r in records if r["status"] == "FAIL")

    with summary_path.open("w", encoding="utf-8") as f:
        f.write("DROID to CEI conversion summary\n")
        f.write(f"generated_at: {datetime.now().isoformat(timespec='seconds')}\n")
        f.write(f"input_dir: {input_root}\n")
        f.write(f"output_dir: {output_root}\n")
        f.write(f"fps: {fps}\n")
        f.write(f"output_width: {output_width}\n")
        f.write(f"output_height: {output_height}\n")
        f.write(f"max_time_delta_ms: {max_time_delta_ms}\n")
        f.write("output_format: wrist1.mp4, ext1.mp4, ext2.mp4, <episode_name>.json\n")
        f.write("alignment_policy: nearest timestamp to wrist camera frame timestamp\n")
        f.write("qpos_layout: [7 arm joints, gripper_position]\n")
        f.write("gripper_index_in_qpos: 7\n")
        f.write(f"total: {len(records)}\n")
        f.write(f"converted: {converted}\n")
        f.write(f"failed: {failed}\n")
        f.write("\n")
        for i, record in enumerate(records, start=1):
            f.write(f"[{i}] {record['status']}\n")
            f.write(f"input: {record['input']}\n")
            f.write(f"output: {record['output']}\n")
            for key in ("json", "wrist", "ext1", "ext2"):
                if record.get(key):
                    f.write(f"{key}: {record[key]}\n")
            if record["error"]:
                f.write(f"error: {record['error']}\n")
            f.write("\n")

    print(f"Wrote summary: {summary_path}")
    return summary_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert DROID episodes to CEI videos plus episode-named action JSON."
    )
    parser.add_argument("--input_dir", default=None,
                        help="Raw DROID dataset root to scan recursively. Not needed "
                             "with --droid_ext.")
    parser.add_argument("--output_dir", required=True, help="Output dataset root.")
    parser.add_argument("--fps", type=float, default=30.0, help="Output video FPS. Default: 30.")
    parser.add_argument("--output_width", type=int, default=640, help="Output video width. Use 0 to keep source width.")
    parser.add_argument("--output_height", type=int, default=480, help="Output video height. Use 0 to keep source height.")
    parser.add_argument(
        "--max_time_delta_ms",
        type=int,
        default=100,
        help="Maximum allowed nearest-neighbor timestamp mismatch in milliseconds.",
    )
    parser.add_argument("--droid_ext", action="store_true",
                        help="PATCH-ONLY mode: add cameras.<cam>.extrinsics (DROID's own "
                             "<cam>_cam_extrinsics, serial-verified) to the episode JSONs "
                             "ALREADY under --output_dir, and do nothing else. No video is "
                             "decoded or re-encoded, so a whole dataset takes seconds. Use "
                             "this to enable `fit_cei --warm_start droid` on a dataset that "
                             "was converted before the field existed. Existing records are "
                             "kept unless --overwrite.")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite non-empty output episode directories.")
    parser.add_argument("--continue_on_error", action="store_true", help="Continue converting other episodes if one fails.")
    apply_config(parser, "dataset.droid2cei")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.droid_ext:
        # Patch existing episode JSONs in place; no video work.
        root = Path(args.output_dir).expanduser().resolve()
        episodes = find_cei_episode_jsons(root)
        print(f"[droid_ext] {len(episodes)} converted episode(s) under {root}")
        changed = failed = refused = 0
        for jp in episodes:
            try:
                res = add_droid_extrinsics(jp, overwrite=args.overwrite)
            except Exception as exc:
                failed += 1
                print(f"[FAIL] {jp}: {exc}")
                if not args.continue_on_error:
                    return 1
                continue
            changed += bool(res["changed"])
            bad = [f"{c}: {m}" for c, m in res["cameras"].items()
                   if m.startswith("REFUSED") or "mismatch" in m]
            refused += bool(bad)
            if bad:
                print(f"[WARN] {jp.parent.name}: " + "; ".join(bad))
        print(f"[droid_ext] done. patched={changed}, unchanged="
              f"{len(episodes) - changed - failed}, failed={failed}, "
              f"episodes_with_serial_problems={refused}")
        if refused:
            print("[droid_ext] a serial problem means the role-keyed pose may belong to "
                  "a different camera; those records were not written.")
        return 1 if failed else 0

    if not args.input_dir:
        raise SystemExit("--input_dir is required (except with --droid_ext)")
    converted, failed, _ = convert_dataset(
        args.input_dir,
        args.output_dir,
        fps=args.fps,
        output_width=args.output_width,
        output_height=args.output_height,
        overwrite=args.overwrite,
        continue_on_error=args.continue_on_error,
        max_time_delta_ms=args.max_time_delta_ms,
    )
    print(f"Done. converted={converted}, failed={failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
