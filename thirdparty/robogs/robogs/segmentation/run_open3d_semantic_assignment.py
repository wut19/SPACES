"""Align MJCF meshes with Open3D and assign semantic IDs to Gaussian splats."""

import argparse
import gc
import json
import os
import sys
from pathlib import Path


def _early_cpu_thread_budget() -> int:
    """Read the thread budget before importing numeric/Open3D libraries."""
    default = os.environ.get(
        "ROBOGS_CPU_THREADS",
        os.environ.get("OMP_NUM_THREADS", "4"),
    )
    try:
        budget = max(1, int(default))
    except ValueError:
        budget = 4
    arguments = sys.argv[1:]
    for index, value in enumerate(arguments):
        if value.startswith("--cpu-threads="):
            try:
                return max(1, int(value.split("=", 1)[1]))
            except ValueError:
                return budget
        if value == "--cpu-threads" and index + 1 < len(arguments):
            try:
                return max(1, int(arguments[index + 1]))
            except ValueError:
                return budget
    return budget


CPU_THREAD_BUDGET = _early_cpu_thread_budget()
for thread_environment_variable in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[thread_environment_variable] = str(CPU_THREAD_BUDGET)

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from robogs.engine.mujoco.robot_config import (  # noqa: E402
    config_initial_pose_path,
    config_mjcf_path,
    load_config_initial_pose,
    load_robot_config,
    semantic_body_map_from_config,
    semantic_name_to_id,
    write_semantic_body_map,
)
from robogs.segmentation.mjcf_semantic_utils import (  # noqa: E402
    append_semantic_id_to_ply,
    apply_transform,
    assign_semantics,
    assign_semantics_volume_aware,
    build_convex_volume_proxies,
    deduplicate_geom_meshes,
    export_mesh_groups,
    extract_group_geom_meshes,
    load_gaussian_ply,
    load_scale_columns,
    matrix_to_quat_wxyz,
    query_tree_in_chunks,
    sample_meshes,
    write_filtered_semantic_plys,
)


METHOD_NAME = "open3d_fpfh_ransac_sim3"


def filter_alignment_points(
    xyz: np.ndarray,
    opacity: np.ndarray,
    min_opacity: float,
) -> tuple[np.ndarray, dict]:
    xyz = np.asarray(xyz, dtype=np.float64)
    finite = np.isfinite(xyz).all(axis=1)
    keep = finite.copy()
    use_opacity = opacity.shape[0] == xyz.shape[0] and np.ptp(opacity) > 1e-12
    if use_opacity:
        probability = 1.0 / (1.0 + np.exp(-np.clip(opacity, -60.0, 60.0)))
        keep &= probability >= min_opacity

    filtered = xyz[keep]
    if filtered.shape[0] < 100:
        raise ValueError(
            f"Alignment filtering kept only {filtered.shape[0]} points. "
            "Lower --min-alignment-opacity or inspect the input PLY."
        )
    return filtered, {
        "input_points": int(xyz.shape[0]),
        "finite_points": int(np.count_nonzero(finite)),
        "used_opacity_filter": bool(use_opacity),
        "min_opacity": float(min_opacity) if use_opacity else None,
        "kept_points": int(filtered.shape[0]),
    }


def robust_normalize(
    points: np.ndarray,
    quantile: float,
) -> tuple[np.ndarray, np.ndarray, float, dict]:
    if not 0.0 <= quantile < 0.5:
        raise ValueError("--normalization-quantile must be in [0, 0.5).")
    lower = np.quantile(points, quantile, axis=0)
    upper = np.quantile(points, 1.0 - quantile, axis=0)
    center = 0.5 * (lower + upper)
    extent = float(np.linalg.norm(upper - lower))
    if not np.isfinite(extent) or extent <= 1e-8:
        raise ValueError("Point cloud has a degenerate robust extent.")
    return (points - center[None, :]) / extent, center, extent, {
        "quantile": float(quantile),
        "lower": lower.tolist(),
        "upper": upper.tolist(),
        "center": center.tolist(),
        "extent": extent,
    }


def make_point_cloud(points: np.ndarray) -> o3d.geometry.PointCloud:
    return o3d.geometry.PointCloud(
        o3d.utility.Vector3dVector(np.asarray(points, dtype=np.float64))
    )


def preprocess_fpfh(
    points: np.ndarray,
    voxel_size: float,
    normal_radius_multiplier: float,
    feature_radius_multiplier: float,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    cloud = make_point_cloud(points).voxel_down_sample(voxel_size)
    if len(cloud.points) < 50:
        raise ValueError(
            f"FPFH preprocessing produced only {len(cloud.points)} points. "
            "Decrease --fpfh-voxel-size."
        )
    cloud.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * normal_radius_multiplier,
            max_nn=40,
        )
    )
    feature = o3d.pipelines.registration.compute_fpfh_feature(
        cloud,
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=voxel_size * feature_radius_multiplier,
            max_nn=100,
        ),
    )
    return cloud, feature


def decompose_similarity(matrix: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    matrix = np.asarray(matrix, dtype=np.float64)
    linear = matrix[:3, :3]
    u, singular_values, vt = np.linalg.svd(linear)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    scale = float(np.mean(singular_values))
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("Open3D returned an invalid scale.")
    return scale, rotation, matrix[:3, 3].copy()


def normalized_to_world_transform(
    normalized_transform: np.ndarray,
    source_center: np.ndarray,
    source_extent: float,
    target_center: np.ndarray,
    target_extent: float,
) -> tuple[float, np.ndarray, np.ndarray]:
    residual_scale, rotation, normalized_translation = decompose_similarity(
        normalized_transform
    )
    scale = target_extent * residual_scale / source_extent
    translation = (
        target_center
        + target_extent * normalized_translation
        - scale * (rotation @ source_center)
    )
    return float(scale), rotation, translation


def sample_mesh_by_area(
    meshes: dict[str, trimesh.Trimesh],
    count: int,
) -> np.ndarray:
    if not meshes:
        raise ValueError("No MJCF semantic meshes were extracted.")
    if count < 1000:
        raise ValueError(
            "--source-samples must be at least 1000 for stable FPFH features; "
            "this option only affects alignment, not semantic-assignment memory."
        )
    merged = trimesh.util.concatenate(list(meshes.values()))
    return np.asarray(merged.sample(count), dtype=np.float64)


def registration_rank(result: o3d.pipelines.registration.RegistrationResult) -> tuple:
    return (
        float(result.fitness),
        -float(result.inlier_rmse),
        int(len(result.correspondence_set)),
    )


def run_open3d_registration(
    meshes: dict[str, trimesh.Trimesh],
    target: np.ndarray,
    args,
) -> tuple[float, np.ndarray, np.ndarray, dict]:
    source = sample_mesh_by_area(meshes, args.source_samples)
    source_norm, source_center, source_extent, source_norm_stats = robust_normalize(
        source, args.normalization_quantile
    )
    target_norm, target_center, target_extent, target_norm_stats = robust_normalize(
        target, args.normalization_quantile
    )

    source_down, source_feature = preprocess_fpfh(
        source_norm,
        args.fpfh_voxel_size,
        args.normal_radius_multiplier,
        args.feature_radius_multiplier,
    )
    target_down, target_feature = preprocess_fpfh(
        target_norm,
        args.fpfh_voxel_size,
        args.normal_radius_multiplier,
        args.feature_radius_multiplier,
    )

    distance_threshold = args.fpfh_voxel_size * args.ransac_distance_multiplier
    ransac_results = []
    for restart in range(args.ransac_restarts):
        o3d.utility.random.seed(args.random_seed + restart)
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down,
            target_down,
            source_feature,
            target_feature,
            True,
            distance_threshold,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(
                with_scaling=False
            ),
            args.ransac_n,
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                    args.ransac_edge_length
                ),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                    distance_threshold
                ),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(
                args.ransac_iterations,
                args.ransac_confidence,
            ),
        )
        ransac_results.append(result)

    valid_results = [
        result
        for result in ransac_results
        if len(result.correspondence_set) >= args.ransac_n
    ]
    if not valid_results:
        raise RuntimeError(
            "Open3D FPFH RANSAC found no valid alignment. Increase "
            "--fpfh-voxel-size or --ransac-distance-multiplier."
        )
    best_ransac = max(valid_results, key=registration_rank)
    final_transform = np.asarray(best_ransac.transformation, dtype=np.float64)

    icp_result = None
    if args.icp_iterations > 0:
        refinement_voxel = args.fpfh_voxel_size * args.icp_voxel_multiplier
        source_refine = make_point_cloud(source_norm).voxel_down_sample(
            refinement_voxel
        )
        target_refine = make_point_cloud(target_norm).voxel_down_sample(
            refinement_voxel
        )
        target_refine.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(
                radius=refinement_voxel * args.normal_radius_multiplier,
                max_nn=40,
            )
        )
        icp_result = o3d.pipelines.registration.registration_icp(
            source_refine,
            target_refine,
            refinement_voxel * args.icp_distance_multiplier,
            final_transform,
            o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            o3d.pipelines.registration.ICPConvergenceCriteria(
                max_iteration=args.icp_iterations
            ),
        )
        if len(icp_result.correspondence_set) > 0:
            final_transform = np.asarray(icp_result.transformation, dtype=np.float64)

    scale, rotation, translation = normalized_to_world_transform(
        final_transform,
        source_center,
        source_extent,
        target_center,
        target_extent,
    )
    transformed_source = apply_transform(source, scale, rotation, translation)
    target_tree = cKDTree(target)
    source_distances, _ = query_tree_in_chunks(
        target_tree,
        transformed_source,
        workers=args.cpu_threads,
        chunk_size=args.query_chunk_size,
    )
    source_tree = cKDTree(transformed_source)
    target_distances, _ = query_tree_in_chunks(
        source_tree,
        target,
        workers=args.cpu_threads,
        chunk_size=args.query_chunk_size,
    )

    def result_stats(result):
        if result is None:
            return None
        return {
            "fitness": float(result.fitness),
            "inlier_rmse": float(result.inlier_rmse),
            "correspondences": int(len(result.correspondence_set)),
            "normalized_transform": np.asarray(
                result.transformation, dtype=np.float64
            ).tolist(),
        }

    registration_stats = {
        "method": METHOD_NAME,
        "source_samples": int(source.shape[0]),
        "target_points": int(target.shape[0]),
        "source_downsampled_points": int(len(source_down.points)),
        "target_downsampled_points": int(len(target_down.points)),
        "source_normalization": source_norm_stats,
        "target_normalization": target_norm_stats,
        "initial_scale_ratio": float(target_extent / source_extent),
        "ransac_restarts": [result_stats(result) for result in ransac_results],
        "selected_ransac": result_stats(best_ransac),
        "icp": result_stats(icp_result),
        "source_to_target_distance_quantiles": {
            str(q): float(np.quantile(source_distances, q))
            for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
        },
        "target_to_source_distance_quantiles": {
            str(q): float(np.quantile(target_distances, q))
            for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
        },
        "transform": {
            "scale": float(scale),
            "rotation_quat": matrix_to_quat_wxyz(rotation),
            "translation": [float(value) for value in translation],
        },
    }
    return scale, rotation, translation, registration_stats


def load_reused_registration(
    stats_path: Path,
) -> tuple[float, np.ndarray, np.ndarray, dict]:
    source_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    transform = source_stats["transform"]
    quaternion_wxyz = np.asarray(transform["rotation_quat"], dtype=np.float64)
    rotation = Rotation.from_quat(np.roll(quaternion_wxyz, -1)).as_matrix()
    registration_stats = dict(source_stats["alignment"])
    registration_stats["reused_from"] = str(stats_path)
    registration_stats["reuse_reason"] = (
        "Preserve a previously quality-checked global Sim(3) while rerunning "
        "volume-aware semantic assignment."
    )
    return (
        float(transform["scale"]),
        rotation,
        np.asarray(transform["translation"], dtype=np.float64),
        registration_stats,
    )


def transform_meshes(
    meshes: dict[str, trimesh.Trimesh],
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> dict[str, trimesh.Trimesh]:
    transformed = {}
    for name, mesh in meshes.items():
        vertices = apply_transform(
            np.asarray(mesh.vertices), scale, rotation, translation
        )
        transformed[name] = trimesh.Trimesh(
            vertices=vertices,
            faces=np.asarray(mesh.faces),
            process=False,
        )
    return transformed


def transform_group_geom_meshes(
    group_geom_meshes: dict[str, list[trimesh.Trimesh]],
    scale: float,
    rotation: np.ndarray,
    translation: np.ndarray,
) -> dict[str, list[trimesh.Trimesh]]:
    return {
        name: [
            trimesh.Trimesh(
                vertices=apply_transform(
                    np.asarray(mesh.vertices), scale, rotation, translation
                ),
                faces=np.asarray(mesh.faces),
                process=False,
            )
            for mesh in meshes
        ]
        for name, meshes in group_geom_meshes.items()
    }


def transform_selected_group_geom_meshes(
    group_geom_meshes: dict[str, list[trimesh.Trimesh]],
    names: set[str],
    matrix: np.ndarray,
) -> dict[str, list[trimesh.Trimesh]]:
    matrix = np.asarray(matrix, dtype=np.float64)
    corrected = dict(group_geom_meshes)
    for name in names:
        corrected[name] = [
            trimesh.Trimesh(
                vertices=(
                    np.asarray(mesh.vertices, dtype=np.float64)
                    @ matrix[:3, :3].T
                    + matrix[:3, 3]
                ),
                faces=np.asarray(mesh.faces),
                process=False,
            )
            for mesh in group_geom_meshes[name]
        ]
    return corrected


def transform_selected_meshes(
    meshes: dict[str, trimesh.Trimesh],
    names: set[str],
    matrix: np.ndarray,
) -> dict[str, trimesh.Trimesh]:
    """Apply a rigid correction to selected semantic mesh groups."""
    matrix = np.asarray(matrix, dtype=np.float64)
    corrected = dict(meshes)
    for name in names:
        mesh = meshes[name]
        vertices = (
            np.asarray(mesh.vertices, dtype=np.float64) @ matrix[:3, :3].T
            + matrix[:3, 3]
        )
        corrected[name] = trimesh.Trimesh(
            vertices=vertices,
            faces=np.asarray(mesh.faces),
            process=False,
        )
    return corrected


def distance_quantiles(distances: np.ndarray) -> dict[str, float]:
    return {
        str(q): float(np.quantile(distances, q))
        for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
    }


def run_local_rigid_refinement(
    meshes: dict[str, trimesh.Trimesh],
    target: np.ndarray,
    args,
) -> tuple[dict[str, trimesh.Trimesh], dict]:
    """Rigidly refine a mounted subassembly against non-arm target points."""
    prefix = args.local_refine_group_prefix
    local_names = [name for name in meshes if name.startswith(prefix)]
    fixed_names = [name for name in meshes if name not in local_names]
    if not local_names:
        raise ValueError(
            f"--local-refine-group-prefix '{prefix}' matched no semantic groups."
        )
    if not fixed_names:
        raise ValueError("Local refinement needs at least one fixed mesh group.")

    count = max(1000, args.local_refine_samples_per_group)
    fixed_samples = np.concatenate(
        [np.asarray(meshes[name].sample(count)) for name in fixed_names],
        axis=0,
    ).astype(np.float64)
    local_samples = np.concatenate(
        [np.asarray(meshes[name].sample(count)) for name in local_names],
        axis=0,
    ).astype(np.float64)

    fixed_distances, _ = query_tree_in_chunks(
        cKDTree(fixed_samples),
        target,
        workers=args.cpu_threads,
        chunk_size=args.query_chunk_size,
    )
    anchor = np.asarray(meshes[local_names[0]].bounds).mean(axis=0)
    source_radius = float(np.linalg.norm(local_samples - anchor, axis=1).max())
    target_radius = source_radius * args.local_refine_radius_multiplier
    target_from_anchor = np.linalg.norm(target - anchor, axis=1)
    target_keep = (
        (fixed_distances > args.local_refine_arm_exclusion_distance)
        & (target_from_anchor <= target_radius)
    )
    local_target = target[target_keep]
    if local_target.shape[0] < 1000:
        raise ValueError(
            "Local refinement retained only "
            f"{local_target.shape[0]} target points; adjust the local-refine "
            "radius or arm-exclusion distance."
        )

    voxel_size = args.local_refine_voxel_size
    source_down, source_feature = preprocess_fpfh(
        local_samples,
        voxel_size,
        args.normal_radius_multiplier,
        args.feature_radius_multiplier,
    )
    target_down, target_feature = preprocess_fpfh(
        local_target,
        voxel_size,
        args.normal_radius_multiplier,
        args.feature_radius_multiplier,
    )

    distance_threshold = voxel_size * args.ransac_distance_multiplier
    ransac_results = []
    for restart in range(args.local_refine_restarts):
        o3d.utility.random.seed(args.random_seed + 1000 + restart)
        result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
            source_down,
            target_down,
            source_feature,
            target_feature,
            True,
            distance_threshold,
            o3d.pipelines.registration.TransformationEstimationPointToPoint(
                with_scaling=False
            ),
            args.ransac_n,
            [
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(
                    args.ransac_edge_length
                ),
                o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(
                    distance_threshold
                ),
            ],
            o3d.pipelines.registration.RANSACConvergenceCriteria(
                args.ransac_iterations,
                args.ransac_confidence,
            ),
        )
        ransac_results.append(result)

    valid_results = [
        result
        for result in ransac_results
        if len(result.correspondence_set) >= args.ransac_n
    ]
    if not valid_results:
        raise RuntimeError("Local FPFH RANSAC found no valid rigid alignment.")
    best_ransac = max(valid_results, key=registration_rank)

    refinement_voxel = voxel_size * args.icp_voxel_multiplier
    source_refine = make_point_cloud(local_samples).voxel_down_sample(
        refinement_voxel
    )
    target_refine = make_point_cloud(local_target).voxel_down_sample(
        refinement_voxel
    )
    target_refine.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(
            radius=refinement_voxel * args.normal_radius_multiplier,
            max_nn=40,
        )
    )
    icp_result = o3d.pipelines.registration.registration_icp(
        source_refine,
        target_refine,
        voxel_size * args.icp_distance_multiplier,
        best_ransac.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(
            max_iteration=args.icp_iterations
        ),
    )
    local_transform = np.asarray(icp_result.transformation, dtype=np.float64)
    transformed_samples = (
        local_samples @ local_transform[:3, :3].T + local_transform[:3, 3]
    )
    target_tree = cKDTree(local_target)
    before_distances, _ = query_tree_in_chunks(
        target_tree,
        local_samples,
        workers=args.cpu_threads,
        chunk_size=args.query_chunk_size,
    )
    after_distances, _ = query_tree_in_chunks(
        target_tree,
        transformed_samples,
        workers=args.cpu_threads,
        chunk_size=args.query_chunk_size,
    )
    before_p90 = float(np.quantile(before_distances, 0.9))
    after_p90 = float(np.quantile(after_distances, 0.9))
    improvement = 1.0 - after_p90 / max(before_p90, 1e-12)
    corrected_anchor = (
        local_transform[:3, :3] @ anchor + local_transform[:3, 3]
    )
    anchor_displacement = float(np.linalg.norm(corrected_anchor - anchor))
    accepted = (
        improvement >= args.local_refine_min_improvement
        and anchor_displacement
        <= source_radius * args.local_refine_max_anchor_displacement_ratio
        and len(icp_result.correspondence_set) > 0
    )

    def registration_result_stats(result):
        return {
            "fitness": float(result.fitness),
            "inlier_rmse": float(result.inlier_rmse),
            "correspondences": int(len(result.correspondence_set)),
            "transform": np.asarray(result.transformation).tolist(),
        }

    stats = {
        "group_prefix": prefix,
        "groups": local_names,
        "fixed_groups": fixed_names,
        "source_samples": int(local_samples.shape[0]),
        "target_points": int(local_target.shape[0]),
        "source_downsampled_points": int(len(source_down.points)),
        "target_downsampled_points": int(len(target_down.points)),
        "anchor": anchor.tolist(),
        "source_radius": source_radius,
        "target_radius": target_radius,
        "anchor_displacement": anchor_displacement,
        "source_to_target_before": distance_quantiles(before_distances),
        "source_to_target_after": distance_quantiles(after_distances),
        "p90_improvement_fraction": float(improvement),
        "ransac_restarts": [
            registration_result_stats(result) for result in ransac_results
        ],
        "selected_ransac": registration_result_stats(best_ransac),
        "icp": registration_result_stats(icp_result),
        "accepted": bool(accepted),
        "applied_transform": local_transform.tolist() if accepted else None,
    }
    if not accepted:
        return meshes, stats
    return transform_selected_meshes(meshes, set(local_names), local_transform), stats


def assign_gaussian_semantics(
    input_ply_path: Path,
    transformed_meshes: dict[str, trimesh.Trimesh],
    output_ply_path: Path,
    part_dir: Path,
    samples_per_group: int,
    volume_samples_per_group: int,
    max_distance: float,
    scale_weight: float,
    semantic_groups: dict[str, int],
    cpu_threads: int,
    query_chunk_size: int,
    group_geom_meshes: dict[str, list[trimesh.Trimesh]] | None = None,
    volume_proxy_max_planes: int = 256,
    volume_proxy_padding: float = 0.01,
    volume_chunk_size: int = 8192,
) -> dict:
    ply, xyz, _opacity = load_gaussian_ply(input_ply_path)
    scale_columns = load_scale_columns(ply)
    samples = sample_meshes(
        transformed_meshes,
        samples_per_group,
        volume_samples_per_group=volume_samples_per_group,
    )
    volume_stats = None
    volume_proxy_stats = None
    geom_deduplication_stats = None
    if group_geom_meshes is None:
        semantic_id, distances, groups = assign_semantics(
            xyz,
            scale_columns,
            samples,
            max_distance=max_distance,
            scale_weight=scale_weight,
            semantic_groups=semantic_groups,
            workers=cpu_threads,
            query_chunk_size=query_chunk_size,
        )
    else:
        unique_geom_meshes, geom_deduplication_stats = deduplicate_geom_meshes(
            group_geom_meshes
        )
        volume_proxies, volume_proxy_stats = build_convex_volume_proxies(
            unique_geom_meshes,
            max_planes=volume_proxy_max_planes,
        )
        semantic_id, distances, groups, volume_stats = (
            assign_semantics_volume_aware(
                xyz,
                scale_columns,
                samples,
                volume_proxies,
                max_distance=max_distance,
                scale_weight=scale_weight,
                semantic_groups=semantic_groups,
                volume_padding=volume_proxy_padding,
                workers=cpu_threads,
                query_chunk_size=query_chunk_size,
                volume_chunk_size=volume_chunk_size,
            )
        )
    append_semantic_id_to_ply(ply, semantic_id, output_ply_path)
    write_filtered_semantic_plys(ply, semantic_id, part_dir)

    semantic_flat = semantic_id.reshape(-1).astype(np.int32)
    mesh_samples = np.concatenate(list(samples.values()), axis=0)
    mesh_to_point, _ = query_tree_in_chunks(
        cKDTree(xyz),
        mesh_samples,
        workers=cpu_threads,
        chunk_size=query_chunk_size,
    )
    semantic_values, semantic_value_counts = np.unique(
        semantic_flat,
        return_counts=True,
    )
    nearest_names, nearest_name_counts = np.unique(groups, return_counts=True)
    mesh_group_to_point_quantiles = {}
    sample_start = 0
    for name, points in samples.items():
        sample_stop = sample_start + points.shape[0]
        mesh_group_to_point_quantiles[name] = distance_quantiles(
            mesh_to_point[sample_start:sample_stop]
        )
        sample_start = sample_stop
    return {
        "output_ply": str(output_ply_path),
        "part_dir": str(part_dir),
        "num_gaussians": int(xyz.shape[0]),
        "assigned_gaussians": int(np.count_nonzero(semantic_flat)),
        "unassigned_gaussians": int(np.count_nonzero(semantic_flat == 0)),
        "semantic_counts": {
            str(int(sid)): int(count)
            for sid, count in zip(semantic_values, semantic_value_counts)
        },
        "nearest_group_counts_before_threshold": {
            str(name): int(count)
            for name, count in zip(nearest_names, nearest_name_counts)
        },
        "mesh_sample_counts": {
            str(name): int(points.shape[0]) for name, points in samples.items()
        },
        "mesh_group_to_point_distance_quantiles": mesh_group_to_point_quantiles,
        "point_to_mesh_distance_quantiles": {
            str(q): float(np.quantile(distances, q))
            for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
        },
        "mesh_to_point_distance_quantiles": {
            str(q): float(np.quantile(mesh_to_point, q))
            for q in [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
        },
        "assignment_mode": (
            "volume_priority_surface_fallback"
            if group_geom_meshes is not None
            else "nearest_surface"
        ),
        "volume_assignment": volume_stats,
        "volume_proxies": volume_proxy_stats,
        "geom_deduplication": geom_deduplication_stats,
    }


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Align an MJCF robot to a Gaussian point cloud with Open3D "
            "FPFH + global RANSAC + point-to-plane ICP, then assign semantic IDs."
        )
    )
    parser.add_argument("--robot-semantic-config", required=True)
    parser.add_argument("--robot-initial-pose", default=None)
    parser.add_argument("--input-ply", required=True)
    parser.add_argument("--output-root", required=True)
    parser.add_argument(
        "--reuse-alignment-stats",
        default=None,
        help=(
            "Reuse the global Sim(3) from an existing quality-checked stats.json "
            "instead of repeating stochastic FPFH/RANSAC registration."
        ),
    )
    parser.add_argument(
        "--source-samples",
        type=int,
        default=100000,
        help=(
            "MJCF surface samples used only for global alignment "
            "(minimum: 1000)."
        ),
    )
    parser.add_argument("--min-alignment-opacity", type=float, default=0.05)
    parser.add_argument("--normalization-quantile", type=float, default=0.01)
    parser.add_argument("--fpfh-voxel-size", type=float, default=0.025)
    parser.add_argument("--normal-radius-multiplier", type=float, default=2.5)
    parser.add_argument("--feature-radius-multiplier", type=float, default=5.0)
    parser.add_argument("--ransac-distance-multiplier", type=float, default=2.0)
    parser.add_argument("--ransac-edge-length", type=float, default=0.85)
    parser.add_argument("--ransac-n", type=int, default=4)
    parser.add_argument("--ransac-iterations", type=int, default=300000)
    parser.add_argument("--ransac-confidence", type=float, default=0.999)
    parser.add_argument("--ransac-restarts", type=int, default=4)
    parser.add_argument("--icp-iterations", type=int, default=50)
    parser.add_argument("--icp-voxel-multiplier", type=float, default=0.5)
    parser.add_argument("--icp-distance-multiplier", type=float, default=1.5)
    parser.add_argument("--semantic-samples-per-group", type=int, default=12000)
    parser.add_argument("--volume-samples-per-group", type=int, default=0)
    parser.add_argument(
        "--volume-aware",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Prioritize per-geom convex volume occupancy for internal Gaussian "
            "centers, with nearest-surface fallback (default: enabled)."
        ),
    )
    parser.add_argument("--volume-proxy-max-planes", type=int, default=256)
    parser.add_argument("--volume-proxy-padding", type=float, default=0.01)
    parser.add_argument("--volume-chunk-size", type=int, default=8192)
    parser.add_argument("--max-distance", type=float, default=0.20)
    parser.add_argument("--scale-weight", type=float, default=2.0)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--cpu-threads", type=int, default=CPU_THREAD_BUDGET)
    parser.add_argument("--query-chunk-size", type=int, default=65536)
    parser.add_argument("--local-refine-group-prefix", default=None)
    parser.add_argument("--local-refine-samples-per-group", type=int, default=8000)
    parser.add_argument("--local-refine-voxel-size", type=float, default=0.04)
    parser.add_argument("--local-refine-restarts", type=int, default=6)
    parser.add_argument(
        "--local-refine-arm-exclusion-distance", type=float, default=0.12
    )
    parser.add_argument("--local-refine-radius-multiplier", type=float, default=1.1)
    parser.add_argument("--local-refine-min-improvement", type=float, default=0.15)
    parser.add_argument(
        "--local-refine-max-anchor-displacement-ratio", type=float, default=0.35
    )
    return parser.parse_args()


def main():
    args = parse_args()
    if args.cpu_threads < 1:
        raise ValueError("--cpu-threads must be at least 1.")
    if args.source_samples < 1000:
        raise ValueError(
            "--source-samples must be at least 1000; it only controls global "
            "alignment and will not reduce semantic-assignment memory."
        )
    if args.query_chunk_size < 1:
        raise ValueError("--query-chunk-size must be at least 1.")
    if args.semantic_samples_per_group < 1:
        raise ValueError("--semantic-samples-per-group must be at least 1.")
    if args.volume_samples_per_group < 0:
        raise ValueError("--volume-samples-per-group cannot be negative.")
    if args.volume_proxy_max_planes < 6:
        raise ValueError("--volume-proxy-max-planes must be at least 6.")
    if args.volume_proxy_padding < 0:
        raise ValueError("--volume-proxy-padding cannot be negative.")
    if args.volume_chunk_size < 1:
        raise ValueError("--volume-chunk-size must be at least 1.")
    if args.local_refine_samples_per_group < 1:
        raise ValueError("--local-refine-samples-per-group must be at least 1.")
    if args.local_refine_voxel_size <= 0:
        raise ValueError("--local-refine-voxel-size must be positive.")
    if args.local_refine_restarts < 1:
        raise ValueError("--local-refine-restarts must be at least 1.")
    np.random.seed(args.random_seed)

    robot_config = load_robot_config(args.robot_semantic_config)
    mjcf_path = config_mjcf_path(robot_config)
    initial_joint_values = load_config_initial_pose(
        robot_config,
        override_path=args.robot_initial_pose,
    )
    input_ply_path = Path(args.input_ply).expanduser().resolve()
    output_root = Path(args.output_root).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    output_ply = output_root / "scene_with_auto_semantics.ply"
    mesh_dir = output_root / "meshes"
    part_dir = output_root / "parts"
    stats_path = output_root / "stats.json"
    robot_config_path = output_root / "robot_semantic_config.json"
    semantic_body_map_path = output_root / "semantic_body_map.json"

    robot_config_copy = {
        key: value
        for key, value in robot_config.items()
        if not key.startswith("_")
    }
    robot_config_path.write_text(
        json.dumps(robot_config_copy, indent=2), encoding="utf-8"
    )
    write_semantic_body_map(robot_config, semantic_body_map_path)
    semantic_groups = semantic_name_to_id(robot_config)

    _input_ply, align_xyz, align_opacity = load_gaussian_ply(input_ply_path)
    target, target_filter_stats = filter_alignment_points(
        align_xyz,
        align_opacity,
        args.min_alignment_opacity,
    )
    print(
        f"Open3D alignment target: {target.shape[0]} points from {input_ply_path}",
        flush=True,
    )

    group_geom_meshes = extract_group_geom_meshes(
        mjcf_path,
        robot_config=robot_config,
        joint_values=initial_joint_values,
    )
    meshes = {
        name: trimesh.util.concatenate(geom_meshes)
        for name, geom_meshes in group_geom_meshes.items()
    }
    if args.reuse_alignment_stats:
        reuse_path = Path(args.reuse_alignment_stats).expanduser().resolve()
        scale, rotation, translation, registration_stats = (
            load_reused_registration(reuse_path)
        )
    else:
        scale, rotation, translation, registration_stats = (
            run_open3d_registration(meshes, target, args)
        )
    print(
        "Open3D alignment: "
        f"scale={scale:.6g}, "
        f"translation={np.asarray(translation).round(6).tolist()}",
        flush=True,
    )
    transformed_meshes = transform_meshes(
        meshes,
        scale,
        rotation,
        translation,
    )
    transformed_group_geom_meshes = transform_group_geom_meshes(
        group_geom_meshes,
        scale,
        rotation,
        translation,
    )
    local_refinement_stats = None
    if args.local_refine_group_prefix:
        transformed_meshes, local_refinement_stats = run_local_rigid_refinement(
            transformed_meshes,
            target,
            args,
        )
        print(
            "Local rigid refinement: "
            f"prefix={args.local_refine_group_prefix!r}, "
            f"accepted={local_refinement_stats['accepted']}, "
            "p90 improvement="
            f"{local_refinement_stats['p90_improvement_fraction']:.1%}",
            flush=True,
        )
        if local_refinement_stats["accepted"]:
            transformed_group_geom_meshes = transform_selected_group_geom_meshes(
                transformed_group_geom_meshes,
                set(local_refinement_stats["groups"]),
                np.asarray(local_refinement_stats["applied_transform"]),
            )
    del _input_ply, align_xyz, align_opacity, target
    gc.collect()
    export_mesh_groups(
        transformed_meshes,
        mesh_dir,
        semantic_groups=semantic_groups,
    )
    stats = assign_gaussian_semantics(
        input_ply_path,
        transformed_meshes,
        output_ply,
        part_dir,
        samples_per_group=args.semantic_samples_per_group,
        volume_samples_per_group=args.volume_samples_per_group,
        max_distance=args.max_distance,
        scale_weight=args.scale_weight,
        semantic_groups=semantic_groups,
        cpu_threads=args.cpu_threads,
        query_chunk_size=args.query_chunk_size,
        group_geom_meshes=(
            transformed_group_geom_meshes if args.volume_aware else None
        ),
        volume_proxy_max_planes=args.volume_proxy_max_planes,
        volume_proxy_padding=args.volume_proxy_padding,
        volume_chunk_size=args.volume_chunk_size,
    )
    stats.update(
        {
            "method": METHOD_NAME,
            "mesh_dir": str(mesh_dir),
            "robot_config": str(robot_config_path),
            "robot_semantic_config": str(
                Path(args.robot_semantic_config).expanduser().resolve()
            ),
            "robot_initial_pose": str(
                Path(args.robot_initial_pose).expanduser().resolve()
                if args.robot_initial_pose
                else config_initial_pose_path(robot_config)
            ),
            "semantic_body_map": str(semantic_body_map_path),
            "semantic_body_map_values": semantic_body_map_from_config(robot_config),
            "joint_names": robot_config.get("joint_names", []),
            "initial_joint_values": [
                float(value) for value in initial_joint_values
            ],
            "semantic_groups": {
                str(group["id"]): {
                    "name": group["name"],
                    "driver_body": group["driver_body"],
                }
                for group in robot_config["semantic_groups"]
            },
            "alignment_input_ply": str(input_ply_path),
            "alignment_filter": target_filter_stats,
            "alignment": registration_stats,
            "local_refinement": local_refinement_stats,
            "transform": {
                "scale": float(scale),
                "rotation_quat": matrix_to_quat_wxyz(rotation),
                "translation": [float(value) for value in translation],
            },
            "alignment_score_name": "open3d_icp_inlier_rmse",
            "alignment_score": float(
                registration_stats["icp"]["inlier_rmse"]
                if registration_stats["icp"] is not None
                else registration_stats["selected_ransac"]["inlier_rmse"]
            ),
            "settings": vars(args),
        }
    )
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
