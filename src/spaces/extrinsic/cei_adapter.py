"""Adapters from the current CEI-DROID episode format to spaces.extrinsic.

The fitter's native inputs are small files: joints.npy, joint_names.json,
intrinsics.json and a mask directory.  The converted CEI dataset already
contains the same information inside each episode JSON, with masks stored in a
parallel dataset tree.  This module keeps that translation in one place.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

from spaces import layout


DEFAULT_CAMERAS = ("wrist", "ext1", "ext2")
DEFAULT_CAMERA_FILES = {
    "wrist": "wrist1.mp4",
    "ext1": "ext1.mp4",
    "ext2": "ext2.mp4",
}

# ---------------------------------------------------------------------------
# Camera-aware fitting defaults.
#
# The fitter solves ONE static ``T_cam_in_urdf_root`` shared by all frames,
# where the root is the URDF root link.  This is only valid when the camera is
# rigid w.r.t. that root frame across the whole episode:
#
#   * ``wrist`` is bolted to the gripper, so the gripper base is a valid static
#     root and we only need the 1-DOF finger joint to model in-frame motion.
#     URDF: gripper-only Robotiq 2F-85.
#
#   * ``ext1`` / ``ext2`` are world-fixed third-person cameras.  The arm sweeps
#     the gripper through the workspace, so the gripper frame is NOT static
#     w.r.t. the camera.  The only frame that IS static is the robot base
#     (``panda_link0``).  We therefore fit the FULL-ARM URDF rooted at the base
#     and feed the 7 Franka arm joints (+ finger) so per-frame FK reproduces the
#     gripper's world motion.  DROID's ``ext*_cam_extrinsics`` is exactly
#     ``T_cam_in_panda_link0`` and becomes a correct warm start.
# ---------------------------------------------------------------------------

_REPO_ROOT = Path(__file__).resolve().parents[3]

def _asset(embodiment: str, *parts: str) -> Path:
    """A file inside an embodiment's description, tolerating both asset layouts.

    Descriptions now live under ``assets/<embodiment>/mjcf/``; they used to sit flat in
    ``assets/<embodiment>/``. Resolving both means this module does not have to be migrated
    in lockstep with the asset tree -- and, more to the point, a hardcoded flat path here
    silently broke the extrinsic fitter when the tree moved, because the failure only
    appears when a fit is attempted.
    """
    base = _REPO_ROOT / "assets" / embodiment
    nested = base.joinpath("mjcf", *parts)
    return nested if nested.exists() else base.joinpath(*parts)


WRIST_URDF = _asset("robotiq_2f_85", "urdf", "robotiq2F85_local.urdf")
ARM_URDF = _asset("franka_robotiq", "urdf", "franka_robotiq.urdf")

DEFAULT_URDF_FOR_CAMERA = {
    "wrist": str(WRIST_URDF),
    "ext1": str(ARM_URDF),
    "ext2": str(ARM_URDF),
}

# DROID joint_positions / qpos[0:7] are the 7 Franka arm joints, in order.
PANDA_ARM_JOINT_NAMES = [f"panda_joint{i}" for i in range(1, 8)]

DEFAULT_JOINT_SOURCE_FOR_CAMERA = {
    "wrist": "gripper",      # 1-DOF Robotiq finger_joint
    "ext1": "qpos",          # 7 arm joints + gripper
    "ext2": "qpos",
}


def default_urdf_for_camera(camera: str) -> str | None:
    """Default URDF path for a CEI camera (full-arm for ext, gripper for wrist)."""
    return DEFAULT_URDF_FOR_CAMERA.get(camera)


def default_joint_source_for_camera(camera: str) -> str:
    """Default CEI joint field to export for a camera."""
    return DEFAULT_JOINT_SOURCE_FOR_CAMERA.get(camera, "gripper")


def default_joint_names_for(camera: str, joint_source: str) -> list[str] | None:
    """URDF joint names matching the columns produced by ``joint_source``.

    Returns ``None`` when :func:`extract_joints` already infers sensible names
    (e.g. the ``gripper`` source → ``["finger_joint"]``).
    """
    if camera in ("ext1", "ext2"):
        if joint_source == "qpos":
            return list(PANDA_ARM_JOINT_NAMES) + ["finger_joint"]
        if joint_source == "joint_positions":
            return list(PANDA_ARM_JOINT_NAMES)
    return None


def read_json(path: str | Path):
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"JSON file not found: {p}")
    if p.stat().st_size == 0:
        raise ValueError(
            f"JSON file is empty (0 bytes): {p}. If this is a CEI episode JSON, "
            f"regenerate it with `python -m spaces.dataset.droid2cei` from the raw DROID data."
        )
    with p.open("r", encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in {p}: {e}") from e


def write_json(path: str | Path, data) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def find_cei_episode_jsons(input_dir: str | Path) -> list[Path]:
    root = Path(input_dir).expanduser().resolve()
    episodes = []
    for json_path in root.rglob("*.json"):
        if json_path.stem == json_path.parent.name:
            episodes.append(json_path)
    return sorted(episodes)


def camera_mask_dir(mask_root: str | Path, episode_json: str | Path, input_root: str | Path, camera: str) -> Path:
    rel = Path(episode_json).parent.relative_to(Path(input_root).expanduser().resolve())
    return layout.mask_dir(Path(mask_root).expanduser().resolve(), rel, camera)


def load_cei_episode(path: str | Path) -> dict:
    data = read_json(path)
    if data.get("format") != "cei_droid_episode":
        raise ValueError(f"Not a CEI-DROID episode JSON: {path}")
    if "frames" not in data or "cameras" not in data:
        raise ValueError(f"CEI episode JSON missing frames/cameras: {path}")
    return data


def extract_joints(data: dict, source: str = "gripper") -> tuple[np.ndarray, list[str], dict]:
    frames = data["frames"]
    if not frames:
        raise ValueError("CEI episode has no frames")

    if source == "gripper":
        values = np.asarray([float(fr["gripper_position"]) for fr in frames], dtype=np.float32)
        joints = np.clip(values.reshape(-1, 1), 0.0, 0.8)
        names = ["finger_joint"]
    elif source == "qpos":
        joints = np.asarray([fr["qpos"] for fr in frames], dtype=np.float32)
        names = [f"qpos_{i}" for i in range(joints.shape[1])]
    elif source == "joint_positions":
        joints = np.asarray([fr["joint_positions"] for fr in frames], dtype=np.float32)
        names = [f"joint_positions_{i}" for i in range(joints.shape[1])]
    else:
        raise ValueError(f"Unsupported joint source: {source}")

    meta = {
        "source": source,
        "num_frames": int(joints.shape[0]),
        "dim": int(joints.shape[1]),
    }
    if source == "gripper":
        meta["note"] = (
            "DROID gripper_position mapped to Robotiq finger_joint and clipped to [0, 0.8] rad."
        )
    return joints, names, meta


def _intrinsics_from_camera_record(camera_record: dict) -> dict | None:
    intr = camera_record.get("intrinsics") or {}
    if not intr.get("available"):
        return None
    if all(k in intr for k in ("fx", "fy", "cx", "cy")):
        return {
            "fx": float(intr["fx"]),
            "fy": float(intr["fy"]),
            "cx": float(intr["cx"]),
            "cy": float(intr["cy"]),
            "image_width": int(camera_record["output_size"]["width"]),
            "image_height": int(camera_record["output_size"]["height"]),
            "source": intr.get("source", "cei_json"),
        }
    value = intr.get("value")
    arr = np.asarray(value, dtype=np.float32) if value is not None else None
    if arr is not None and arr.shape == (3, 3):
        return {
            "fx": float(arr[0, 0]),
            "fy": float(arr[1, 1]),
            "cx": float(arr[0, 2]),
            "cy": float(arr[1, 2]),
            "image_width": int(camera_record["output_size"]["width"]),
            "image_height": int(camera_record["output_size"]["height"]),
            "source": intr.get("source", "cei_json.value"),
        }
    return None


def build_intrinsics(
    data: dict,
    camera: str,
    *,
    fallback_at_source_size: dict | None = None,
    fallback_hfov_deg: float = 87.0,
    fallback_vfov_deg: float = 58.0,
) -> dict:
    if camera not in data["cameras"]:
        raise KeyError(f"Camera {camera!r} not in episode JSON")
    camera_record = data["cameras"][camera]
    real_intr = _intrinsics_from_camera_record(camera_record)
    if real_intr is not None:
        return real_intr

    source_size = camera_record.get("source_size") or {}
    output_size = camera_record.get("output_size") or {}
    downsample = camera_record.get("downsample") or {}
    src_w = int(source_size.get("width", 0))
    src_h = int(source_size.get("height", 0))
    out_w = int(output_size.get("width", 0))
    out_h = int(output_size.get("height", 0))
    if src_w <= 0 or src_h <= 0 or out_w <= 0 or out_h <= 0:
        raise ValueError(f"CEI camera record is missing source/output size: {camera_record}")

    if fallback_at_source_size is None or all(v is None for v in fallback_at_source_size.values()):
        used_default = True
    else:
        used_default = False

    # Size-derived default (used when no / partial fallback is given): principal
    # point at the SOURCE-image centre and focals derived from the camera FoV
    # (default RealSense D435 depth: 87 deg H x 58 deg W). Everything is scaled
    # to output_size below. Any explicit --fallback_* value overrides its default.
    import math
    fx_src = (src_w / 2.0) / math.tan(math.radians(fallback_hfov_deg / 2.0))
    fy_src = (src_h / 2.0) / math.tan(math.radians(fallback_vfov_deg / 2.0))
    size_default = {
        "fx": fx_src, "fy": fy_src,
        "cx": src_w / 2.0, "cy": src_h / 2.0,
        "width": src_w, "height": src_h,
    }
    base = dict(size_default)
    if fallback_at_source_size:
        for k, v in fallback_at_source_size.items():
            if v is not None:
                base[k] = v
    partial = (not used_default) and any(
        (fallback_at_source_size or {}).get(k) is None for k in ("fx", "fy", "cx", "cy"))
    base_w = int(base.get("width", src_w))
    base_h = int(base.get("height", src_h))
    out_w = int(camera_record["output_size"]["width"])
    out_h = int(camera_record["output_size"]["height"])
    sx = float(downsample.get("scale_x", out_w / float(src_w)))
    sy = float(downsample.get("scale_y", out_h / float(src_h)))
    if base_w != src_w:
        sx = out_w / float(base_w)
    if base_h != src_h:
        sy = out_h / float(base_h)
    if used_default:
        src_note = "fallback_default_fov_scaled_from_source_size"
    elif partial:
        src_note = "fallback_partial+fov_default_scaled_from_source_size"
    else:
        src_note = "fallback_scaled_from_cei_source_size"
    return {
        "fx": float(base["fx"]) * sx,
        "fy": float(base["fy"]) * sy,
        "cx": float(base["cx"]) * sx,
        "cy": float(base["cy"]) * sy,
        "image_width": out_w,
        "image_height": out_h,
        "source": src_note,
        "source_size": {"width": src_w, "height": src_h},
        "output_size": {"width": out_w, "height": out_h},
        "downsample": {
            "scale_x": sx,
            "scale_y": sy,
            "method": downsample.get("method", "cei_json"),
        },
        "fallback_intrinsics_reference_size": {"width": base_w, "height": base_h},
        "fallback_fov_deg": {"h": fallback_hfov_deg, "v": fallback_vfov_deg},
        "note": (
            "No real intrinsics were present in the CEI metadata. "
            + ("A FoV-derived default (principal point at the source-image "
               f"centre, focals from {fallback_hfov_deg:g}deg H x {fallback_vfov_deg:g}deg V FoV) was used"
               if used_default else
               "Explicit fallback intrinsics"
               + (f" (with FoV-derived defaults, {fallback_hfov_deg:g}x{fallback_vfov_deg:g} deg, "
                  "for the unspecified values)" if partial else ""))
            + " were scaled by the CEI source_size/output_size. Replace with real "
            "calibration for metric-quality fitting."
        ),
    }


def rotvec_xyz_to_matrix(vec6) -> np.ndarray:
    """Convert (x, y, z, rx, ry, rz) axis-angle pose vector to 4x4 matrix."""
    x, y, z, rx, ry, rz = [float(v) for v in vec6]
    rotvec = np.asarray([rx, ry, rz], dtype=np.float64)
    theta = float(np.linalg.norm(rotvec))
    if theta < 1e-9:
        R = np.eye(3, dtype=np.float64)
    else:
        k = rotvec / theta
        K = np.array(
            [[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]],
            dtype=np.float64,
        )
        R = np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = np.asarray([x, y, z], dtype=np.float32)
    return T


def euler_xyz_to_matrix(vec6) -> np.ndarray:
    """Convert DROID (x, y, z, roll, pitch, yaw) Euler-xyz pose to 4x4."""
    x, y, z, roll, pitch, yaw = [float(v) for v in vec6]
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.from_euler("xyz", [roll, pitch, yaw]).as_matrix().astype(np.float32)
    T[:3, 3] = np.asarray([x, y, z], dtype=np.float32)
    return T


def droid_stored_init_extrinsic(data: dict, camera: str) -> dict | None:
    """Warm start from DROID's OWN stored extrinsic for a third-person camera.

    Prefers the ``cameras.<cam>.extrinsics`` record that ``droid2cei`` writes; for
    episodes converted before that field existed it falls back to reading
    ``<cam>_cam_extrinsics`` straight out of the raw ``metadata_*.json`` that the
    episode JSON points at (``source_metadata`` / ``source_episode_dir``).

    Only useful for ``ext1``/``ext2``: the value is ``T_cam_in_robot_base`` with
    the root at ``panda_link0``, i.e. the frame the full-arm URDF uses. The wrist
    camera is gripper-mounted and its stored pose is per-frame, so it is refused.

    Measured against hand-picked fits on a DROID episode, this pose is 12-28 cm
    and up to 25 deg off — far too coarse to use directly (silhouette IoU ~0.03),
    but it lands in the right basin for a COARSE + FINE CMA-ES refinement, which
    reproduced the hand-picked pose to ~1-3 cm / ~2-3 deg. So it is a warm start,
    never an answer.
    """
    if camera == "wrist":
        return None
    rec = (data.get("cameras") or {}).get(camera) or {}
    ext = rec.get("extrinsics") or {}
    value = ext.get("value")
    source = ext.get("source", f"cei_json.cameras.{camera}.extrinsics")
    if ext.get("available") and value is not None and len(value) == 6:
        # The pose must belong to the camera we are about to fit. metadata keys
        # extrinsics by ROLE while the video/masks are keyed by SERIAL, so a
        # role/serial mix-up would fit this camera's silhouette to another
        # camera's pose -- wrong, but with a plausible IoU. Refuse instead.
        cam_serial = str(rec.get("serial") or "") or None
        ext_serial = str(ext.get("serial") or "") or None
        if cam_serial and ext_serial and cam_serial != ext_serial:
            raise ValueError(
                f"{camera}: stored extrinsic belongs to serial {ext_serial} but this "
                f"camera's video/masks are serial {cam_serial}. Refusing to use a "
                f"mismatched pose as a warm start; re-run "
                f"`droid2cei --droid_ext --overwrite` to rebuild the record."
            )
        verified = ext.get("verified") or {}
        if verified.get("status") == "mismatch":
            raise ValueError(
                f"{camera}: the role-keyed metadata pose and the serial-keyed "
                f"trajectory.h5 pose disagree (max|delta|="
                f"{verified.get('max_abs_delta')}), so the stored extrinsic cannot be "
                f"attributed to this camera. Use --warm_start gui for it."
            )
    else:
        value, source, ext_serial = None, None, None
        for key in ("source_metadata", "source_episode_dir"):
            raw = data.get(key)
            if not raw:
                continue
            p = Path(raw)
            candidates = ([p] if p.is_file() else sorted(p.glob("metadata_*.json"))
                          if p.is_dir() else [])
            for c in candidates:
                try:
                    meta = json.loads(c.read_text())
                except Exception:  # noqa: BLE001 - unreadable metadata is not fatal
                    continue
                v = meta.get(f"{camera}_cam_extrinsics")
                if v is not None and len(v) == 6:
                    # Same correspondence guard as the primary path: the raw
                    # metadata's role -> serial mapping must agree with the serial
                    # this episode's video and masks were built from.
                    cam_serial = str(rec.get("serial") or "") or None
                    raw_serial = meta.get(f"{camera}_cam_serial")
                    if (cam_serial and raw_serial is not None
                            and str(raw_serial) != cam_serial):
                        raise ValueError(
                            f"{camera}: {c.name} maps {camera} to serial {raw_serial}, "
                            f"but this episode's video/masks are serial {cam_serial}. "
                            f"Refusing a possibly mismatched warm start."
                        )
                    value, source = v, f"{c}:{camera}_cam_extrinsics"
                    break
            if value is not None:
                break
    if value is None:
        return None
    T = euler_xyz_to_matrix(value)
    return {
        "T_cam_in_root": T.tolist(),
        "T_cam_in_urdf_root": T.tolist(),
        "root_frame": "panda_link0",
        "convention": "opencv (x-right, y-down, z-forward)",
        "source": source,
        "camera": camera,
        "serial": str(rec.get("serial") or "") or None,
        "raw_6vec_xyz_euler_xyz": [float(v) for v in value],
        "note": ("DROID's stored extrinsic. COARSE + FINE refinement is required: "
                 "on its own it projects the arm well off the observed silhouette."),
    }


def metadata_init_extrinsic(data: dict, camera: str) -> dict | None:
    rec = data["cameras"].get(camera)
    if not rec:
        return None
    if camera == "wrist":
        gripper_offset = rec.get("droid_gripper_offset") or {}
        selected_side = gripper_offset.get("selected_side", "left")
        side_record = (gripper_offset.get("sides") or {}).get(selected_side) or {}
        value = side_record.get("value")
        if gripper_offset.get("available") and value is not None and len(value) == 6:
            T = euler_xyz_to_matrix(value)
            return {
                "T_cam_in_root": T.tolist(),
                "T_cam_in_urdf_root": T.tolist(),
                "root_frame": "droid_gripper_frame",
                "source": side_record.get("source", "cei_json.cameras.wrist.droid_gripper_offset"),
                "raw_6vec_xyz_euler_xyz": [float(v) for v in value],
                "warning": (
                    "This warm start is T_cam_in_droid_gripper_frame from the DROID H5 "
                    "gripper_offset field. Use it only with a URDF whose root frame is "
                    "aligned to the same DROID gripper frame, or provide the fixed transform "
                    "from that frame to the URDF root."
                ),
            }
    ext = rec.get("extrinsics") or {}
    value = ext.get("value")
    if not ext.get("available") or value is None:
        return None
    if len(value) != 6:
        return None
    # DROID camera_extrinsics are 6-vec (x, y, z, roll, pitch, yaw) with the
    # rotation as Euler-xyz radians (NOT axis-angle) -- same convention as the
    # wrist branch above.
    T = euler_xyz_to_matrix(value)
    return {
        "T_cam_in_root": T.tolist(),
        "T_cam_in_urdf_root": T.tolist(),
        "root_frame": "panda_link0",
        "source": ext.get("source", "cei_json.camera.extrinsics"),
        "raw_6vec_xyz_euler_xyz": [float(v) for v in value],
        "note": (
            "DROID ext1/ext2_cam_extrinsics is T_cam_in_robot_base "
            "(root = panda_link0), rotation = Euler-xyz radians. It is a correct "
            "warm start ONLY when fitting the full-arm URDF "
            "(assets/franka_robotiq) whose root link is panda_link0 -- NOT the "
            "gripper-only URDF. With the full-arm URDF this init is usually close "
            "usable as the warm start passed to --init_extrinsic, though the "
            "browser picker is the intended source (this field's convention is "
            "unreliable)."
        ),
    }


def prepare_cei_inputs(
    *,
    episode_json: str | Path,
    output_dir: str | Path,
    camera: str = "wrist",
    joint_source: str = "gripper",
    joint_names: list[str] | None = None,
    fallback_intrinsics_at_source_size: dict | None = None,
    fallback_hfov_deg: float = 87.0,
    fallback_vfov_deg: float = 58.0,
) -> dict:
    data = load_cei_episode(episode_json)
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    joints, inferred_names, joint_meta = extract_joints(data, source=joint_source)
    names = list(joint_names) if joint_names is not None else inferred_names
    if len(names) != joints.shape[1]:
        raise ValueError(
            f"joint_names has {len(names)} entries but joints has {joints.shape[1]} columns"
        )
    intr = build_intrinsics(
        data,
        camera,
        fallback_at_source_size=fallback_intrinsics_at_source_size,
        fallback_hfov_deg=fallback_hfov_deg,
        fallback_vfov_deg=fallback_vfov_deg,
    )
    init = metadata_init_extrinsic(data, camera)

    joints_path = output_dir / "joints.npy"
    joint_names_path = output_dir / "joint_names.json"
    intr_path = output_dir / "intrinsics.json"
    np.save(joints_path, joints.astype(np.float32))
    write_json(joint_names_path, names)
    write_json(intr_path, intr)

    init_path = None
    if init is not None:
        init_path = output_dir / "init_extrinsic.json"
        write_json(init_path, init)

    summary = {
        "episode_json": str(Path(episode_json).expanduser().resolve()),
        "episode_name": data.get("episode_name"),
        "camera": camera,
        "joint_meta": joint_meta,
        "joints": str(joints_path),
        "joint_names": str(joint_names_path),
        "intrinsics": str(intr_path),
        "init_extrinsic": str(init_path) if init_path else None,
        "num_frames": int(joints.shape[0]),
        "camera_file": data["cameras"][camera]["file"],
        "camera_source_size": data["cameras"][camera].get("source_size"),
        "camera_output_size": data["cameras"][camera].get("output_size"),
        "camera_downsample": data["cameras"][camera].get("downsample"),
    }
    write_json(output_dir / "prepare_summary.json", summary)
    return summary
