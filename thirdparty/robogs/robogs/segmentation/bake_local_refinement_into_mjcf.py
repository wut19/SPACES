"""Bake an accepted scene-space hand refinement into an MJCF mount pose."""

import argparse
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robogs.engine.mujoco.robot_config import (
    config_mjcf_path,
    load_config_initial_pose,
    load_robot_config,
    resolve_body_id,
    set_mujoco_joint_values,
)


def body_transform(data: mujoco.MjData, body_id: int) -> np.ndarray:
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.asarray(data.xmat[body_id]).reshape(3, 3)
    transform[:3, 3] = np.asarray(data.xpos[body_id])
    return transform


def lowest_common_ancestor(model: mujoco.MjModel, body_ids: list[int]) -> int:
    if not body_ids:
        raise ValueError("No semantic bodies were selected for mount refinement.")
    ancestor_sets = []
    for body_id in body_ids:
        ancestors = []
        current = int(body_id)
        while current > 0:
            ancestors.append(current)
            current = int(model.body_parentid[current])
        ancestor_sets.append(set(ancestors))
    common = set.intersection(*ancestor_sets)
    if not common:
        raise ValueError("Selected bodies have no common non-world ancestor.")

    def depth(body_id: int) -> int:
        result = 0
        while body_id > 0:
            result += 1
            body_id = int(model.body_parentid[body_id])
        return result

    return max(common, key=depth)


def scene_refinement_to_robot(
    scene_refinement: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    scene_from_robot = np.eye(4, dtype=np.float64)
    scene_from_robot[:3, :3] = scale * rotation
    scene_from_robot[:3, 3] = translation
    return (
        np.linalg.inv(scene_from_robot)
        @ scene_refinement
        @ scene_from_robot
    )


def format_vector(values: np.ndarray) -> str:
    return " ".join(f"{float(value):.12g}" for value in values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-semantic-config", required=True)
    parser.add_argument("--segmentation-stats", required=True)
    parser.add_argument("--output-mjcf", required=True)
    parser.add_argument("--output-config", required=True)
    args = parser.parse_args()

    config_path = Path(args.robot_semantic_config).expanduser().resolve()
    stats_path = Path(args.segmentation_stats).expanduser().resolve()
    output_mjcf = Path(args.output_mjcf).expanduser().resolve()
    output_config = Path(args.output_config).expanduser().resolve()
    config = load_robot_config(config_path)
    raw_config = {
        key: value for key, value in config.items() if not key.startswith("_")
    }
    stats = json.loads(stats_path.read_text(encoding="utf-8"))
    refinement = stats.get("local_refinement")
    if not refinement or not refinement.get("accepted"):
        raise ValueError(
            f"{stats_path} does not contain an accepted local refinement."
        )

    mjcf_path = config_mjcf_path(config)
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    initial_q = load_config_initial_pose(config)
    set_mujoco_joint_values(model, data, config["joint_names"], initial_q)

    selected_group_names = set(refinement["groups"])
    selected_body_names = sorted(
        {
            str(item["body"])
            for group in config["semantic_groups"]
            if str(group["name"]) in selected_group_names
            for item in group["items"]
        }
    )
    selected_body_ids = [
        resolve_body_id(model, body_name) for body_name in selected_body_names
    ]
    root_body_id = lowest_common_ancestor(model, selected_body_ids)
    parent_body_id = int(model.body_parentid[root_body_id])
    root_body_name = mujoco.mj_id2name(
        model, mujoco.mjtObj.mjOBJ_BODY, root_body_id
    )

    transform_stats = stats["transform"]
    rotation_xyzw = np.roll(
        np.asarray(transform_stats["rotation_quat"], dtype=np.float64), -1
    )
    global_rotation = Rotation.from_quat(rotation_xyzw).as_matrix()
    robot_refinement = scene_refinement_to_robot(
        np.asarray(refinement["applied_transform"], dtype=np.float64),
        float(transform_stats["scale"]),
        global_rotation,
        np.asarray(transform_stats["translation"], dtype=np.float64),
    )
    original_root_world = body_transform(data, root_body_id)
    parent_world = body_transform(data, parent_body_id)
    corrected_root_local = (
        np.linalg.inv(parent_world)
        @ robot_refinement
        @ original_root_world
    )
    corrected_rotation = corrected_root_local[:3, :3]
    u, _singular_values, vt = np.linalg.svd(corrected_rotation)
    corrected_rotation = u @ vt
    if np.linalg.det(corrected_rotation) < 0:
        u[:, -1] *= -1
        corrected_rotation = u @ vt
    quaternion_xyzw = Rotation.from_matrix(corrected_rotation).as_quat()
    quaternion_wxyz = np.roll(quaternion_xyzw, 1)

    tree = ET.parse(mjcf_path)
    root_element = next(
        (
            element
            for element in tree.getroot().iter("body")
            if element.get("name") == root_body_name
        ),
        None,
    )
    if root_element is None:
        raise ValueError(f"Could not find body '{root_body_name}' in {mjcf_path}.")
    root_element.set("pos", format_vector(corrected_root_local[:3, 3]))
    root_element.set("quat", format_vector(quaternion_wxyz))
    output_mjcf.parent.mkdir(parents=True, exist_ok=True)
    ET.indent(tree, space="  ")
    tree.write(output_mjcf, encoding="utf-8", xml_declaration=True)

    relative_mjcf = Path(
        __import__("os").path.relpath(output_mjcf, output_config.parent)
    )
    raw_config["mjcf"] = relative_mjcf.as_posix()
    raw_config["mount_refinement"] = {
        "source_stats": str(stats_path),
        "source_mjcf": str(mjcf_path),
        "root_body": root_body_name,
        "selected_groups": sorted(selected_group_names),
        "scene_transform": refinement["applied_transform"],
        "robot_transform": robot_refinement.tolist(),
        "corrected_root_local_transform": corrected_root_local.tolist(),
    }
    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(
        json.dumps(raw_config, indent=2), encoding="utf-8"
    )

    corrected_model = mujoco.MjModel.from_xml_path(str(output_mjcf))
    print(
        json.dumps(
            {
                "output_mjcf": str(output_mjcf),
                "output_config": str(output_config),
                "root_body": root_body_name,
                "nbody": int(corrected_model.nbody),
                "njnt": int(corrected_model.njnt),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
