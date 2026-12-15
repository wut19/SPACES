import json
from pathlib import Path
from typing import Dict, Iterable, Mapping, Optional, Sequence, Union

import mujoco
import numpy as np
import torch

from robogs.engine.mujoco.robot_config import resolve_body_id, resolve_joint_id

try:
    from deform_util import matrix_to_quaternion, quaternion_to_matrix, sh_rotation_torch
except ModuleNotFoundError:
    from robogs.deform_util import matrix_to_quaternion, quaternion_to_matrix, sh_rotation_torch


def build_semantic_tensor_cache(xyz, features_dc, features_extra, opacities, scales, rots, semantic_id):
    semantic_np = np.asarray(semantic_id).reshape(-1).astype(np.int32)
    unique_ids = np.unique(semantic_np)
    cache = {}

    feature_extra_shape = tuple(features_extra.shape[1:])
    rotation_shape = tuple(rots.shape[1:])
    feature_dc_shape = tuple(features_dc.shape[1:])
    opacity_shape = tuple(opacities.shape[1:])
    scale_shape = tuple(scales.shape[1:])

    cache["_empty"] = (
        torch.empty((0, 3), dtype=torch.float32),
        torch.empty((0,) + opacity_shape, dtype=torch.float32),
        torch.empty((0,) + scale_shape, dtype=torch.float32),
        torch.empty((0,) + feature_extra_shape, dtype=torch.float32),
        torch.empty((0,) + rotation_shape, dtype=torch.float32),
        torch.empty((0,) + feature_dc_shape, dtype=torch.float32),
        torch.empty((0, 1), dtype=torch.float32),
    )

    for sid in unique_ids:
        mask = semantic_np == sid
        cache[int(sid)] = (
            torch.as_tensor(xyz[mask], dtype=torch.float32),
            torch.as_tensor(opacities[mask], dtype=torch.float32),
            torch.as_tensor(scales[mask], dtype=torch.float32),
            torch.as_tensor(features_extra[mask], dtype=torch.float32),
            torch.as_tensor(rots[mask], dtype=torch.float32),
            torch.as_tensor(features_dc[mask], dtype=torch.float32),
            torch.as_tensor(semantic_id[mask].reshape(-1, 1), dtype=torch.float32),
        )

    return cache


def parse_joint_names(joint_names: Union[str, Sequence[str], None]) -> list[str]:
    if joint_names is None:
        raise ValueError("robot_joint_names is required for MuJoCo FK.")
    if isinstance(joint_names, str):
        names = [name.strip() for name in joint_names.split(",") if name.strip()]
        if not names:
            raise ValueError("robot_joint_names cannot be empty.")
        return names
    return [str(name) for name in joint_names]


def load_semantic_body_map(path: Optional[str]) -> Dict[int, str]:
    if not path:
        raise ValueError("robot_semantic_body_map is required for MuJoCo FK.")
    with Path(path).open("r", encoding="utf-8") as f:
        raw = json.load(f)
    return {int(k): str(v) for k, v in raw.items()}


def _set_joint_values(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_names: Sequence[str],
    joint_values: Sequence[float],
) -> None:
    if len(joint_names) != len(joint_values):
        raise ValueError(
            f"Expected {len(joint_names)} joint values for {joint_names}, got {len(joint_values)}"
        )
    data.qpos[:] = model.qpos0
    for joint_name, value in zip(joint_names, joint_values):
        joint_id = resolve_joint_id(model, joint_name)
        qpos_adr = int(model.jnt_qposadr[joint_id])
        data.qpos[qpos_adr] = float(value)
    mujoco.mj_forward(model, data)


def _body_transform(model: mujoco.MjModel, data: mujoco.MjData, body_name: str) -> torch.Tensor:
    body_id = resolve_body_id(model, body_name)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = data.xmat[body_id].reshape(3, 3)
    transform[:3, 3] = data.xpos[body_id]
    return torch.as_tensor(transform, dtype=torch.float32)


def _body_transforms_for_q(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_names: Sequence[str],
    joint_values: Sequence[float],
    body_names: Iterable[str],
) -> Dict[str, torch.Tensor]:
    _set_joint_values(model, data, joint_names, joint_values)
    return {body_name: _body_transform(model, data, body_name) for body_name in body_names}


def _inverse_transform(transform: torch.Tensor) -> torch.Tensor:
    inverse = torch.eye(4, dtype=transform.dtype, device=transform.device)
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    inverse[:3, :3] = rotation.T
    inverse[:3, 3] = -(rotation.T @ translation)
    return inverse


def _append_outputs(outputs, xyz, opacities, scales, features_extra, rots, features_dc, semantic_id):
    outputs["xyz"].append(xyz)
    outputs["opacities"].append(opacities)
    outputs["scales"].append(scales)
    outputs["features_extra"].append(features_extra)
    outputs["rots"].append(rots)
    outputs["features_dc"].append(features_dc)
    outputs["semantic_id"].append(semantic_id)


def _concat_cached_entries(entries):
    if len(entries) == 1:
        return entries[0]
    return tuple(torch.cat(values, dim=0) for values in zip(*entries))


def _transform_cached_entry(
    entry,
    initial_inverse: torch.Tensor,
    current_transform: torch.Tensor,
    *,
    rotate_sh: bool,
):
    xyz, opacities, scales, features_extra, rots, features_dc, semantic_id = entry
    if xyz.shape[0] == 0:
        return entry

    inv_rotation = initial_inverse[:3, :3]
    inv_translation = initial_inverse[:3, 3]
    cur_rotation = current_transform[:3, :3]
    cur_translation = current_transform[:3, 3]

    local_xyz = xyz @ inv_rotation.T + inv_translation
    deformed_xyz = local_xyz @ cur_rotation.T + cur_translation

    rotation_delta = cur_rotation @ inv_rotation
    rot_mats = quaternion_to_matrix(rots)
    deformed_rots = matrix_to_quaternion(torch.matmul(rotation_delta[None, :, :], rot_mats))
    if rotate_sh:
        deformed_features_extra = sh_rotation_torch(features_extra, features_dc, rotation_delta)
    else:
        deformed_features_extra = features_extra

    return (
        deformed_xyz,
        opacities,
        scales,
        deformed_features_extra,
        deformed_rots,
        features_dc,
        semantic_id,
    )


def load_joint_trajectory(
    path: Union[str, Path],
    *,
    joint_names: Union[str, Sequence[str], None] = None,
    trajectory_index: int = 0,
) -> np.ndarray:
    joint_names = parse_joint_names(joint_names)
    trajectory = np.load(path).astype(np.float32)

    if trajectory.ndim == 1:
        trajectory = trajectory.reshape(1, -1)
    elif trajectory.ndim == 3:
        if trajectory_index < 0 or trajectory_index >= trajectory.shape[0]:
            raise ValueError(
                f"robot_joint_trajectory_index {trajectory_index} is outside trajectory batch "
                f"with {trajectory.shape[0]} entries."
            )
        trajectory = trajectory[trajectory_index]
    elif trajectory.ndim != 2:
        raise ValueError(
            f"Expected joint trajectory with shape (T, D) or (B, T, D), got {trajectory.shape}"
        )

    required_dim = len(joint_names)
    if trajectory.shape[-1] != required_dim:
        raise ValueError(
            f"Joint trajectory has {trajectory.shape[-1]} dims, but {required_dim} joint names were requested."
        )

    if trajectory.shape[0] < 1:
        raise ValueError("Joint trajectory must contain at least one frame.")
    return np.ascontiguousarray(trajectory, dtype=np.float32)


def deform_robot_mujoco_trajectory(
    xyz,
    features_dc,
    features_extra,
    opacities,
    scales,
    rots,
    semantic_id,
    *,
    semantic_cache,
    mjcf_path: str,
    q_trajectory: np.ndarray,
    initial_q: Optional[np.ndarray] = None,
    joint_names: Union[str, Sequence[str], None] = None,
    semantic_body_map: Optional[Mapping[int, str]] = None,
    rotate_sh: bool = True,
):
    """Rigidly deform semantic Gaussian groups with MuJoCo FK.

    The input Gaussian centers must already be in the MJCF robot base frame.
    """
    if semantic_cache is None:
        semantic_cache = build_semantic_tensor_cache(
            xyz, features_dc, features_extra, opacities, scales, rots, semantic_id
        )

    joint_names = parse_joint_names(joint_names)
    q_trajectory = np.asarray(q_trajectory, dtype=np.float32)
    if q_trajectory.ndim != 2:
        raise ValueError(f"q_trajectory must have shape (T, D), got {q_trajectory.shape}")
    if len(joint_names) != int(q_trajectory.shape[1]):
        raise ValueError(
            f"robot_joint_names has {len(joint_names)} entries but trajectory has "
            f"{q_trajectory.shape[1]} values per frame"
        )
    if q_trajectory.shape[0] < 1:
        raise ValueError("q_trajectory must contain at least one frame.")
    if initial_q is None:
        initial_q = q_trajectory[0]
    initial_q = np.asarray(initial_q, dtype=np.float32)
    if initial_q.ndim != 1:
        raise ValueError(f"initial_q must have shape (D,), got {initial_q.shape}")
    if len(joint_names) != int(initial_q.shape[0]):
        raise ValueError(
            f"robot_joint_names has {len(joint_names)} entries but initial_q has "
            f"{initial_q.shape[0]} values"
        )

    if semantic_body_map is None:
        raise ValueError("semantic_body_map is required for MuJoCo FK.")
    semantic_body_map = dict(semantic_body_map)
    body_names = sorted(set(semantic_body_map.values()))
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)

    initial_transforms = _body_transforms_for_q(model, data, joint_names, initial_q, body_names)
    initial_inverse = {
        body_name: _inverse_transform(transform) for body_name, transform in initial_transforms.items()
    }

    semantic_ids = sorted(k for k in semantic_cache.keys() if isinstance(k, int))
    body_to_entries = {}
    transform_groups = []
    seen_bodies = set()
    for semantic_id_value in semantic_ids:
        entry = semantic_cache[semantic_id_value]
        body_name = semantic_body_map.get(int(semantic_id_value))
        if body_name is None:
            transform_groups.append((None, entry))
            continue
        body_to_entries.setdefault(body_name, []).append(entry)
        if body_name not in seen_bodies:
            transform_groups.append((body_name, None))
            seen_bodies.add(body_name)
    body_cache = {
        body_name: _concat_cached_entries(entries)
        for body_name, entries in body_to_entries.items()
    }

    for current_q in q_trajectory:
        current_transforms = _body_transforms_for_q(model, data, joint_names, current_q, body_names)

        outputs = {
            "xyz": [],
            "opacities": [],
            "scales": [],
            "features_extra": [],
            "rots": [],
            "features_dc": [],
            "semantic_id": [],
        }

        for body_name, static_entry in transform_groups:
            if body_name is None:
                _append_outputs(outputs, *static_entry)
                continue

            deformed_entry = _transform_cached_entry(
                body_cache[body_name],
                initial_inverse[body_name],
                current_transforms[body_name],
                rotate_sh=rotate_sh,
            )
            _append_outputs(outputs, *deformed_entry)

        yield (
            torch.cat(outputs["xyz"], dim=0).cpu().numpy(),
            torch.cat(outputs["opacities"], dim=0).cpu().numpy(),
            torch.cat(outputs["scales"], dim=0).cpu().numpy(),
            torch.cat(outputs["features_extra"], dim=0).cpu().numpy(),
            torch.cat(outputs["rots"], dim=0).cpu().numpy(),
            torch.cat(outputs["features_dc"], dim=0).transpose(1, 2).cpu().numpy(),
            torch.cat(outputs["semantic_id"], dim=0).cpu().numpy(),
        )
