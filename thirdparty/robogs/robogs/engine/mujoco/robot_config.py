import json
from pathlib import Path
from typing import Mapping, Sequence

import mujoco
import numpy as np


SCHEMA_VERSION = 1
BODY_ID_PREFIX = "body_id:"
JOINT_ID_PREFIX = "joint_id:"


def _resolve_path(value: str | Path, *, config_path: str | Path | None = None) -> Path:
    path = Path(value)
    if path.is_absolute():
        return path
    candidates = []
    if config_path is not None:
        candidates.append(Path(config_path).resolve().parent / path)
    candidates.append(path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def load_robot_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with path.open("r", encoding="utf-8") as f:
        config = json.load(f)
    if int(config.get("schema_version", 0)) != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported robot semantic config schema_version={config.get('schema_version')}; "
            f"expected {SCHEMA_VERSION}."
        )
    config["_config_path"] = str(path)
    validate_robot_config(config)
    return config


def validate_robot_config(config: Mapping) -> None:
    if not config.get("mjcf") and not config.get("model_path"):
        raise ValueError("Robot semantic config must contain 'mjcf'.")
    joint_names = config.get("joint_names")
    if not isinstance(joint_names, list) or not joint_names:
        raise ValueError("Robot semantic config must contain a non-empty 'joint_names' list.")
    if len(set(joint_names)) != len(joint_names):
        raise ValueError("Robot semantic config joint_names contains duplicates.")

    groups = config.get("semantic_groups")
    if not isinstance(groups, list) or not groups:
        raise ValueError("Robot semantic config must contain a non-empty 'semantic_groups' list.")
    ids = []
    names = []
    for group in groups:
        ids.append(int(group["id"]))
        names.append(str(group["name"]))
        if not group.get("driver_body"):
            raise ValueError(f"Semantic group {group.get('name')} is missing driver_body.")
        items = group.get("items")
        if not isinstance(items, list) or not items:
            raise ValueError(f"Semantic group {group.get('name')} must contain non-empty items.")
    if len(set(ids)) != len(ids):
        raise ValueError("Semantic group ids must be unique.")
    if len(set(names)) != len(names):
        raise ValueError("Semantic group names must be unique.")


def config_mjcf_path(config: Mapping) -> Path:
    return _resolve_path(config.get("mjcf") or config.get("model_path"), config_path=config.get("_config_path"))


def config_trajectory_path(config: Mapping, override: str | Path | None = None) -> Path:
    value = override or config.get("trajectory")
    if not value:
        raise ValueError("Robot semantic config must contain 'trajectory', or pass --robot-joint-trajectory.")
    return _resolve_path(value, config_path=config.get("_config_path"))


def config_initial_pose_path(config: Mapping, override: str | Path | None = None) -> Path:
    value = override or config.get("initial_pose")
    if not value:
        raise ValueError("Robot semantic config must contain 'initial_pose', or pass --robot-initial-pose.")
    return _resolve_path(value, config_path=config.get("_config_path"))


def semantic_name_to_id(config: Mapping) -> dict[str, int]:
    return {str(group["name"]): int(group["id"]) for group in config["semantic_groups"]}


def semantic_body_map_from_config(config: Mapping) -> dict[int, str]:
    return {int(group["id"]): str(group["driver_body"]) for group in config["semantic_groups"]}


def write_semantic_body_map(config: Mapping, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(semantic_body_map_from_config(config), indent=2), encoding="utf-8")


def robot_config_joint_names(config: Mapping) -> list[str]:
    return [str(name) for name in config["joint_names"]]


def resolve_body_id(model: mujoco.MjModel, body_ref: str | int) -> int:
    if isinstance(body_ref, int):
        body_id = body_ref
    else:
        text = str(body_ref)
        if text.startswith(BODY_ID_PREFIX):
            body_id = int(text[len(BODY_ID_PREFIX) :])
        else:
            body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, text)
    if body_id < 0 or body_id >= model.nbody:
        raise ValueError(f"Cannot resolve body reference '{body_ref}'.")
    return int(body_id)


def resolve_joint_id(model: mujoco.MjModel, joint_ref: str | int) -> int:
    if isinstance(joint_ref, int):
        joint_id = joint_ref
    else:
        text = str(joint_ref)
        if text.startswith(JOINT_ID_PREFIX):
            joint_id = int(text[len(JOINT_ID_PREFIX) :])
        else:
            joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, text)
    if joint_id < 0 or joint_id >= model.njnt:
        raise ValueError(f"Cannot resolve joint reference '{joint_ref}'.")
    return int(joint_id)


def is_scalar_fk_joint(model: mujoco.MjModel, joint_id: int) -> bool:
    joint_type = int(model.jnt_type[joint_id])
    return joint_type in {
        int(mujoco.mjtJoint.mjJNT_HINGE),
        int(mujoco.mjtJoint.mjJNT_SLIDE),
    }


def set_mujoco_joint_values(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    joint_refs: Sequence[str],
    joint_values: Sequence[float],
) -> None:
    if len(joint_refs) != len(joint_values):
        raise ValueError(
            f"Expected {len(joint_refs)} joint values for {list(joint_refs)}, got {len(joint_values)}."
        )
    data.qpos[:] = model.qpos0
    for ref, value in zip(joint_refs, joint_values):
        joint_id = resolve_joint_id(model, ref)
        if not is_scalar_fk_joint(model, joint_id):
            raise ValueError(f"Joint '{ref}' is not a scalar hinge/slide joint.")
        data.qpos[int(model.jnt_qposadr[joint_id])] = float(value)
    mujoco.mj_forward(model, data)


def load_config_trajectory(
    config: Mapping,
    *,
    override_path: str | Path | None = None,
    trajectory_index: int = 0,
) -> np.ndarray:
    trajectory_path = config_trajectory_path(config, override=override_path)
    trajectory = np.load(trajectory_path).astype(np.float32)
    if trajectory.ndim == 1:
        trajectory = trajectory.reshape(1, -1)
    elif trajectory.ndim == 3:
        if trajectory_index < 0 or trajectory_index >= trajectory.shape[0]:
            raise ValueError(
                f"trajectory_index {trajectory_index} is outside trajectory batch "
                f"with {trajectory.shape[0]} entries."
            )
        trajectory = trajectory[trajectory_index]
    elif trajectory.ndim != 2:
        raise ValueError(f"Expected trajectory shape (T, D) or (B, T, D), got {trajectory.shape}.")

    joint_count = len(robot_config_joint_names(config))
    if trajectory.shape[1] != joint_count:
        raise ValueError(
            f"Trajectory {trajectory_path} has {trajectory.shape[1]} dims, "
            f"but config joint_names has {joint_count} entries."
        )
    if trajectory.shape[0] < 1:
        raise ValueError("Trajectory must contain at least one frame.")
    return np.ascontiguousarray(trajectory, dtype=np.float32)


def load_config_initial_pose(
    config: Mapping,
    *,
    override_path: str | Path | None = None,
) -> np.ndarray:
    pose_path = config_initial_pose_path(config, override=override_path)
    pose = np.load(pose_path).astype(np.float32)
    if pose.ndim == 2 and pose.shape[0] == 1:
        pose = pose[0]
    elif pose.ndim != 1:
        raise ValueError(f"Expected initial pose shape (D,) or (1, D), got {pose.shape}.")

    joint_count = len(robot_config_joint_names(config))
    if pose.shape[0] != joint_count:
        raise ValueError(
            f"Initial pose {pose_path} has {pose.shape[0]} dims, "
            f"but config joint_names has {joint_count} entries."
        )
    return np.ascontiguousarray(pose, dtype=np.float32)
