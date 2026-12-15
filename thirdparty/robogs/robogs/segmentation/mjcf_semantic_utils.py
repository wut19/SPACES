"""MJCF mesh extraction and Gaussian semantic-assignment utilities."""

from pathlib import Path
from typing import Optional, Sequence

import mujoco
import numpy as np
import trimesh
from plyfile import PlyData, PlyElement
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.spatial.transform import Rotation

from robogs.engine.mujoco.robot_config import (
    load_config_initial_pose,
    resolve_body_id,
    set_mujoco_joint_values,
)


def matrix_to_quat_wxyz(matrix: np.ndarray) -> list[float]:
    quaternion = Rotation.from_matrix(matrix).as_quat()
    return [
        float(quaternion[3]),
        float(quaternion[0]),
        float(quaternion[1]),
        float(quaternion[2]),
    ]


def apply_transform(
    points: np.ndarray,
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> np.ndarray:
    return scale * (points @ rotation.T) + translation


def _as_name_set(value) -> set[str]:
    if value is None:
        return set()
    if isinstance(value, str):
        return {value}
    return {str(item) for item in value}


def _geom_name(model: mujoco.MjModel, geom_id: int) -> str:
    return (
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, int(geom_id)) or ""
    )


def _mesh_name(model: mujoco.MjModel, geom_id: int) -> str:
    mesh_id = int(model.geom_dataid[geom_id])
    if mesh_id < 0:
        return ""
    return mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_MESH, mesh_id) or ""


def resolve_group_geom_ids(model: mujoco.MjModel, group: dict) -> list[int]:
    selected: list[int] = []
    seen: set[int] = set()
    for item in group.get("items", []):
        body_name = item.get("body")
        if not body_name:
            raise ValueError(
                f"Semantic group {group.get('name')} has an item without 'body'."
            )
        body_id = resolve_body_id(model, body_name)
        mesh_names = _as_name_set(item.get("mesh")) | _as_name_set(
            item.get("meshes")
        )
        geom_names = _as_name_set(item.get("geom")) | _as_name_set(
            item.get("geoms")
        )
        if not mesh_names and not geom_names:
            raise ValueError(
                f"Semantic group {group.get('name')} item for body "
                f"'{body_name}' must specify 'mesh(es)' or 'geom(s)'."
            )

        matches = []
        for geom_id in range(model.ngeom):
            if int(model.geom_bodyid[geom_id]) != body_id:
                continue
            if int(model.geom_type[geom_id]) != int(mujoco.mjtGeom.mjGEOM_MESH):
                continue
            mesh_ok = not mesh_names or _mesh_name(model, geom_id) in mesh_names
            geom_ok = not geom_names or _geom_name(model, geom_id) in geom_names
            if mesh_ok and geom_ok:
                matches.append(int(geom_id))

        if not matches and not bool(item.get("optional", False)):
            raise ValueError(
                f"Semantic group {group.get('name')} item did not match any "
                f"mesh geom: {item}"
            )
        for geom_id in matches:
            if geom_id not in seen:
                seen.add(geom_id)
                selected.append(geom_id)

    if not selected:
        raise ValueError(
            f"Semantic group {group.get('name')} did not select any mesh geoms."
        )
    return selected


def extract_group_geom_meshes(
    mjcf_path: Path,
    robot_config: Optional[dict] = None,
    joint_values: Optional[Sequence[float]] = None,
) -> dict[str, list[trimesh.Trimesh]]:
    if robot_config is None:
        raise ValueError(
            "extract_group_geom_meshes requires a robot semantic configuration."
        )
    if joint_values is None:
        joint_values = load_config_initial_pose(robot_config)

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    set_mujoco_joint_values(
        model,
        data,
        robot_config["joint_names"],
        joint_values,
    )

    group_meshes: dict[str, list[trimesh.Trimesh]] = {
        str(group["name"]): [] for group in robot_config["semantic_groups"]
    }
    for group in robot_config["semantic_groups"]:
        group_name = str(group["name"])
        for geom_id in resolve_group_geom_ids(model, group):
            mesh_id = int(model.geom_dataid[geom_id])
            if mesh_id < 0:
                continue

            vertex_start = int(model.mesh_vertadr[mesh_id])
            vertex_stop = vertex_start + int(model.mesh_vertnum[mesh_id])
            face_start = int(model.mesh_faceadr[mesh_id])
            face_stop = face_start + int(model.mesh_facenum[mesh_id])

            vertices = np.asarray(
                model.mesh_vert[vertex_start:vertex_stop],
                dtype=np.float64,
            )
            faces = np.asarray(
                model.mesh_face[face_start:face_stop],
                dtype=np.int64,
            )
            rotation = np.asarray(
                data.geom_xmat[geom_id], dtype=np.float64
            ).reshape(3, 3)
            translation = np.asarray(
                data.geom_xpos[geom_id], dtype=np.float64
            )
            vertices = vertices @ rotation.T + translation
            group_meshes[group_name].append(
                trimesh.Trimesh(
                    vertices=vertices,
                    faces=faces,
                    process=False,
                )
            )

    return {name: meshes for name, meshes in group_meshes.items() if meshes}


def extract_group_meshes(
    mjcf_path: Path,
    robot_config: Optional[dict] = None,
    joint_values: Optional[Sequence[float]] = None,
) -> dict[str, trimesh.Trimesh]:
    """Extract one concatenated world-space mesh for every semantic group."""
    group_geom_meshes = extract_group_geom_meshes(
        mjcf_path,
        robot_config=robot_config,
        joint_values=joint_values,
    )
    return {
        group_name: trimesh.util.concatenate(meshes)
        for group_name, meshes in group_geom_meshes.items()
    }


def deduplicate_geom_meshes(
    group_geom_meshes: dict[str, list[trimesh.Trimesh]],
) -> tuple[dict[str, list[trimesh.Trimesh]], dict[str, dict[str, int]]]:
    """Remove duplicate visual/collision meshes without splitting any mesh.

    Generated MJCF assets commonly include the same mesh twice on a body: once
    for rendering and once for collision.  Keeping both would not change the
    occupied volume, but it would double the convex-proxy work.
    """
    deduplicated: dict[str, list[trimesh.Trimesh]] = {}
    stats: dict[str, dict[str, int]] = {}
    for name, meshes in group_geom_meshes.items():
        unique: list[trimesh.Trimesh] = []
        signatures: set[tuple] = set()
        for mesh in meshes:
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            faces = np.asarray(mesh.faces, dtype=np.int64)
            if vertices.size == 0:
                continue
            bounds = np.round(np.asarray(mesh.bounds), decimals=9)
            centroid = np.round(vertices.mean(axis=0), decimals=9)
            signature = (
                int(vertices.shape[0]),
                int(faces.shape[0]),
                tuple(bounds.reshape(-1).tolist()),
                tuple(centroid.tolist()),
            )
            if signature in signatures:
                continue
            signatures.add(signature)
            unique.append(mesh)
        if unique:
            deduplicated[name] = unique
        stats[name] = {
            "input_geoms": int(len(meshes)),
            "unique_geoms": int(len(unique)),
            "duplicates_removed": int(len(meshes) - len(unique)),
        }
    return deduplicated, stats


def load_gaussian_ply(path: Path) -> tuple[PlyData, np.ndarray, np.ndarray]:
    ply = PlyData.read(path)
    vertex = ply["vertex"]
    xyz = np.stack(
        [np.asarray(vertex[name]) for name in ["x", "y", "z"]],
        axis=1,
    ).astype(np.float64)
    if "opacity" in vertex:
        opacity = np.asarray(vertex["opacity"], dtype=np.float64)
    else:
        opacity = np.zeros(xyz.shape[0], dtype=np.float64)
    return ply, xyz, opacity


def sample_meshes(
    meshes: dict[str, trimesh.Trimesh],
    samples_per_group: int,
    volume_samples_per_group: int = 0,
) -> dict[str, np.ndarray]:
    count = max(128, samples_per_group)
    volume_count = max(0, volume_samples_per_group)
    samples = {}
    for name, mesh in meshes.items():
        surface = np.asarray(mesh.sample(count), dtype=np.float64)
        volume = sample_watertight_components(mesh, volume_count)
        if volume.size:
            samples[name] = np.concatenate([surface, volume], axis=0)
        else:
            samples[name] = surface
    return samples


def sample_watertight_components(
    mesh: trimesh.Trimesh,
    count: int,
) -> np.ndarray:
    """Sample a watertight group's volume without copying connected components.

    Splitting detailed robot meshes can materialize thousands of component
    meshes and exhaust memory. Gaussian splats represent surfaces, so volume
    sampling is optional; when requested, only an already-watertight semantic
    group is sampled as a whole.
    """
    if count <= 0 or not mesh.is_watertight:
        return np.empty((0, 3), dtype=np.float64)
    volume = abs(float(mesh.volume))
    if not np.isfinite(volume) or volume <= 1e-12:
        return np.empty((0, 3), dtype=np.float64)
    try:
        return np.asarray(
            trimesh.sample.volume_mesh(mesh, count),
            dtype=np.float64,
        )
    except Exception:
        return np.empty((0, 3), dtype=np.float64)


def query_tree_in_chunks(
    tree: cKDTree,
    query_points: np.ndarray,
    *,
    workers: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Query a KD-tree with explicit CPU and peak-memory bounds."""
    query_points = np.asarray(query_points, dtype=np.float64)
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if chunk_size < 1:
        raise ValueError("chunk_size must be at least 1")

    distances = np.empty(query_points.shape[0], dtype=np.float64)
    indices = np.empty(query_points.shape[0], dtype=np.intp)
    for start in range(0, query_points.shape[0], chunk_size):
        stop = min(start + chunk_size, query_points.shape[0])
        chunk_distances, chunk_indices = tree.query(
            query_points[start:stop],
            k=1,
            workers=workers,
        )
        distances[start:stop] = chunk_distances
        indices[start:stop] = chunk_indices
    return distances, indices


def distance_quantiles(distances: np.ndarray) -> dict[str, float]:
    distances = np.asarray(distances, dtype=np.float64)
    return {
        str(q): float(np.quantile(distances, q))
        for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
    }


def assign_semantics(
    xyz: np.ndarray,
    scales: Optional[np.ndarray],
    samples: dict[str, np.ndarray],
    max_distance: float,
    scale_weight: float,
    semantic_groups: Optional[dict[str, int]] = None,
    workers: int = 1,
    query_chunk_size: int = 65536,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    xyz = np.asarray(xyz, dtype=np.float64)
    if semantic_groups is None:
        semantic_groups = {
            name: index for index, name in enumerate(samples, start=1)
        }

    group_names = list(samples)
    if not group_names:
        raise ValueError("No semantic mesh samples were provided.")
    missing_ids = [name for name in group_names if name not in semantic_groups]
    if missing_ids:
        raise ValueError(f"Missing semantic IDs for mesh groups: {missing_ids}")

    sample_arrays = []
    sample_group_indices = []
    for group_index, name in enumerate(group_names):
        points = np.asarray(samples[name], dtype=np.float64)
        points = points[np.isfinite(points).all(axis=1)]
        if points.shape[0] == 0:
            raise ValueError(f"Semantic mesh group '{name}' has no finite samples.")
        sample_arrays.append(points)
        sample_group_indices.append(
            np.full(points.shape[0], group_index, dtype=np.int32)
        )

    combined_samples = np.concatenate(sample_arrays, axis=0)
    combined_group_indices = np.concatenate(sample_group_indices, axis=0)
    best_distances, nearest_sample_indices = query_tree_in_chunks(
        cKDTree(combined_samples),
        xyz,
        workers=workers,
        chunk_size=query_chunk_size,
    )
    best_group_indices = combined_group_indices[nearest_sample_indices]
    best_group = np.asarray(group_names, dtype=object)[best_group_indices]

    radius_bonus: float | np.ndarray
    if scales is not None:
        radius_bonus = scale_weight * np.exp(scales.max(axis=1))
    else:
        radius_bonus = 0.0

    keep = best_distances <= max_distance + radius_bonus
    semantic_ids = np.zeros(xyz.shape[0], dtype=np.float32)
    group_semantic_ids = np.asarray(
        [semantic_groups[name] for name in group_names],
        dtype=np.float32,
    )
    semantic_ids[keep] = group_semantic_ids[best_group_indices[keep]]
    return semantic_ids.reshape(-1, 1), best_distances, best_group


def _fibonacci_support_directions(count: int) -> np.ndarray:
    """Return deterministic unit directions for a bounded convex proxy."""
    count = max(6, int(count))
    axes = np.concatenate([np.eye(3), -np.eye(3)], axis=0)
    remaining = count - axes.shape[0]
    if remaining <= 0:
        return axes[:count]
    indices = np.arange(remaining, dtype=np.float64) + 0.5
    z = 1.0 - 2.0 * indices / remaining
    radius = np.sqrt(np.maximum(0.0, 1.0 - z * z))
    golden_angle = np.pi * (3.0 - np.sqrt(5.0))
    phi = indices * golden_angle
    fibonacci = np.stack(
        [radius * np.cos(phi), radius * np.sin(phi), z], axis=1
    )
    return np.concatenate([axes, fibonacci], axis=0)


def build_convex_volume_proxies(
    group_geom_meshes: dict[str, list[trimesh.Trimesh]],
    *,
    max_planes: int = 256,
) -> tuple[dict[str, list[dict[str, np.ndarray | str]]], dict]:
    """Build bounded per-geom convex occupancy proxies.

    Exact convex-hull planes are retained when their count is small.  Detailed
    rounded CAD meshes can have thousands of hull triangles, so those are
    replaced with a fixed-size support-plane approximation.  This keeps both
    runtime and peak memory independent of original triangle count.
    """
    if max_planes < 6:
        raise ValueError("max_planes must be at least 6")
    proxies: dict[str, list[dict[str, np.ndarray | str]]] = {}
    group_stats: dict[str, dict] = {}
    fallback_directions = _fibonacci_support_directions(max_planes)
    for name, meshes in group_geom_meshes.items():
        group_proxies: list[dict[str, np.ndarray | str]] = []
        methods: list[str] = []
        plane_counts: list[int] = []
        for mesh in meshes:
            vertices = np.asarray(mesh.vertices, dtype=np.float64)
            vertices = vertices[np.isfinite(vertices).all(axis=1)]
            if vertices.shape[0] < 4:
                continue
            method = "exact_convex_hull"
            try:
                hull = ConvexHull(vertices)
                equations = np.asarray(hull.equations, dtype=np.float64)
                normals = equations[:, :3]
                offsets = -equations[:, 3]
                if normals.shape[0] > max_planes:
                    method = "bounded_support_hull"
                    normals = fallback_directions
                    offsets = np.max(vertices @ normals.T, axis=0)
            except QhullError:
                method = "bounded_support_hull"
                normals = fallback_directions
                offsets = np.max(vertices @ normals.T, axis=0)
            normal_lengths = np.linalg.norm(normals, axis=1)
            valid = normal_lengths > 1e-12
            normals = normals[valid] / normal_lengths[valid, None]
            offsets = offsets[valid] / normal_lengths[valid]
            if normals.shape[0] < 4:
                continue
            group_proxies.append(
                {
                    "normals": normals,
                    "offsets": offsets,
                    "bounds": np.asarray(mesh.bounds, dtype=np.float64),
                    "method": method,
                }
            )
            methods.append(method)
            plane_counts.append(int(normals.shape[0]))
        proxies[name] = group_proxies
        group_stats[name] = {
            "proxy_geoms": int(len(group_proxies)),
            "methods": methods,
            "plane_counts": plane_counts,
            "total_planes": int(sum(plane_counts)),
        }
    return proxies, group_stats


def assign_semantics_volume_aware(
    xyz: np.ndarray,
    scales: Optional[np.ndarray],
    samples: dict[str, np.ndarray],
    volume_proxies: dict[str, list[dict[str, np.ndarray | str]]],
    max_distance: float,
    scale_weight: float,
    semantic_groups: dict[str, int],
    *,
    volume_padding: float = 0.01,
    workers: int = 1,
    query_chunk_size: int = 65536,
    volume_chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Assign centers inside body volumes first, then use surface fallback.

    A point contained by more than one semantic body's proxy is assigned to the
    body for which it is deepest inside.  Remaining points use the same
    scale-aware nearest-surface rule as :func:`assign_semantics`.
    """
    if volume_padding < 0:
        raise ValueError("volume_padding cannot be negative")
    if volume_chunk_size < 1:
        raise ValueError("volume_chunk_size must be at least 1")
    surface_ids, surface_distances, surface_groups = assign_semantics(
        xyz,
        scales,
        samples,
        max_distance,
        scale_weight,
        semantic_groups=semantic_groups,
        workers=workers,
        query_chunk_size=query_chunk_size,
    )
    xyz = np.asarray(xyz, dtype=np.float64)
    group_names = list(samples)
    best_depth = np.full(xyz.shape[0], -np.inf, dtype=np.float64)
    second_depth = np.full(xyz.shape[0], -np.inf, dtype=np.float64)
    best_group_index = np.full(xyz.shape[0], -1, dtype=np.int32)
    containing_groups = np.zeros(xyz.shape[0], dtype=np.uint16)
    group_inside_counts: dict[str, int] = {}

    for group_index, name in enumerate(group_names):
        group_depth = np.full(xyz.shape[0], -np.inf, dtype=np.float64)
        for proxy in volume_proxies.get(name, []):
            normals = np.asarray(proxy["normals"], dtype=np.float64)
            offsets = np.asarray(proxy["offsets"], dtype=np.float64)
            bounds = np.asarray(proxy["bounds"], dtype=np.float64)
            bbox_keep = np.all(
                (xyz >= bounds[0] - volume_padding)
                & (xyz <= bounds[1] + volume_padding),
                axis=1,
            )
            candidate_indices = np.flatnonzero(bbox_keep)
            for start in range(0, candidate_indices.shape[0], volume_chunk_size):
                indices = candidate_indices[start : start + volume_chunk_size]
                clearances = offsets[None, :] - xyz[indices] @ normals.T
                depths = clearances.min(axis=1) + volume_padding
                inside = depths >= 0.0
                if np.any(inside):
                    inside_indices = indices[inside]
                    group_depth[inside_indices] = np.maximum(
                        group_depth[inside_indices], depths[inside]
                    )

        group_inside = np.isfinite(group_depth)
        group_inside_counts[name] = int(np.count_nonzero(group_inside))
        containing_groups[group_inside] += 1
        better = group_depth > best_depth
        second_depth[better] = best_depth[better]
        best_depth[better] = group_depth[better]
        best_group_index[better] = group_index
        between = (~better) & (group_depth > second_depth)
        second_depth[between] = group_depth[between]

    volume_keep = best_group_index >= 0
    semantic_ids = surface_ids.reshape(-1).copy()
    final_groups = np.asarray(surface_groups, dtype=object).copy()
    group_semantic_ids = np.asarray(
        [semantic_groups[name] for name in group_names], dtype=np.float32
    )
    semantic_ids[volume_keep] = group_semantic_ids[
        best_group_index[volume_keep]
    ]
    final_groups[volume_keep] = np.asarray(group_names, dtype=object)[
        best_group_index[volume_keep]
    ]
    overlap = containing_groups > 1
    confidence = np.full(xyz.shape[0], np.nan, dtype=np.float64)
    confidence[volume_keep & ~overlap] = best_depth[volume_keep & ~overlap]
    confidence[overlap] = best_depth[overlap] - second_depth[overlap]
    stats = {
        "volume_assigned_gaussians": int(np.count_nonzero(volume_keep)),
        "surface_fallback_assigned_gaussians": int(
            np.count_nonzero((~volume_keep) & (surface_ids.reshape(-1) != 0))
        ),
        "unassigned_gaussians": int(np.count_nonzero(semantic_ids == 0)),
        "overlap_gaussians": int(np.count_nonzero(overlap)),
        "group_inside_counts_before_overlap_resolution": group_inside_counts,
        "volume_depth_quantiles": distance_quantiles(best_depth[volume_keep])
        if np.any(volume_keep)
        else {},
        "overlap_confidence_quantiles": distance_quantiles(confidence[overlap])
        if np.any(overlap)
        else {},
    }
    return (
        semantic_ids.reshape(-1, 1),
        surface_distances,
        final_groups,
        stats,
    )


def load_scale_columns(ply: PlyData) -> Optional[np.ndarray]:
    vertex = ply["vertex"]
    property_names = [prop.name for prop in vertex.properties]
    scale_names = [
        f"scale_{index}"
        for index in range(3)
        if f"scale_{index}" in property_names
    ]
    if not scale_names:
        return None
    return np.stack(
        [np.asarray(vertex[name]) for name in scale_names],
        axis=1,
    ).astype(np.float64)


def append_semantic_id_to_ply(
    input_ply: PlyData,
    semantic_id: np.ndarray,
    output_path: Path,
):
    vertex = input_ply["vertex"]
    dtype = [(prop.name, vertex[prop.name].dtype) for prop in vertex.properties]
    if "semantic_id" not in vertex:
        dtype.append(("semantic_id", "f4"))
    rows = np.empty(vertex.count, dtype=dtype)
    for prop in vertex.properties:
        rows[prop.name] = vertex[prop.name]
    rows["semantic_id"] = semantic_id.reshape(-1).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    PlyData(
        [PlyElement.describe(rows, "vertex")],
        text=input_ply.text,
        comments=input_ply.comments,
    ).write(output_path)


def write_filtered_semantic_plys(
    input_ply: PlyData,
    semantic_id: np.ndarray,
    output_dir: Path,
):
    vertex = input_ply["vertex"]
    output_dir.mkdir(parents=True, exist_ok=True)
    semantic_flat = semantic_id.reshape(-1).astype(np.int32)
    dtype = [(prop.name, vertex[prop.name].dtype) for prop in vertex.properties]
    if "semantic_id" not in vertex:
        dtype.append(("semantic_id", "f4"))

    for semantic_value in sorted(set(semantic_flat.tolist()) - {0}):
        mask = semantic_flat == semantic_value
        rows = np.empty(int(mask.sum()), dtype=dtype)
        for prop in vertex.properties:
            rows[prop.name] = vertex[prop.name][mask]
        rows["semantic_id"] = semantic_flat[mask].astype(np.float32)
        PlyData(
            [PlyElement.describe(rows, "vertex")],
            text=input_ply.text,
            comments=input_ply.comments,
        ).write(output_dir / f"filtered_class_{semantic_value}.ply")


def export_mesh_groups(
    meshes: dict[str, trimesh.Trimesh],
    output_dir: Path,
    semantic_groups: Optional[dict[str, int]] = None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    if semantic_groups is None:
        semantic_groups = {
            name: index for index, name in enumerate(meshes, start=1)
        }
    for name, mesh in meshes.items():
        semantic_id = semantic_groups.get(name)
        if semantic_id is None:
            raise ValueError(f"Missing semantic id for mesh group '{name}'.")
        mesh.export(output_dir / f"{int(semantic_id):02d}_{name}.ply")
