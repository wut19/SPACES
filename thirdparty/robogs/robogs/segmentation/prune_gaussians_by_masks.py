import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np
from plyfile import PlyData, PlyElement


CURRENT_FILE_DIR = os.path.dirname(__file__)
WORKSPACE_DIR = os.path.dirname(CURRENT_FILE_DIR)
sys.path.append(WORKSPACE_DIR)

from vis.utils.colmap import Parser  # noqa: E402


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def load_gaussian_ply(input_ply: Path) -> tuple[PlyData, np.ndarray, np.ndarray]:
    plydata = PlyData.read(input_ply)
    try:
        vertex = plydata["vertex"]
    except KeyError as exc:
        raise ValueError(f"{input_ply} does not contain a vertex element.") from exc

    names = set(vertex.data.dtype.names or ())
    missing = [name for name in ("x", "y", "z") if name not in names]
    if missing:
        raise ValueError(f"{input_ply} is missing required PLY fields: {missing}")

    means = np.stack(
        (
            np.asarray(vertex.data["x"], dtype=np.float64),
            np.asarray(vertex.data["y"], dtype=np.float64),
            np.asarray(vertex.data["z"], dtype=np.float64),
        ),
        axis=1,
    )
    if "opacity" in names:
        opacities = np.asarray(vertex.data["opacity"], dtype=np.float32)
    else:
        opacities = np.full(means.shape[0], 20.0, dtype=np.float32)
    return plydata, means, opacities


def load_aligned_mask(parser: Parser, index: int) -> np.ndarray:
    if parser.mask_paths is None:
        raise ValueError("Parser was created without mask paths.")

    image = imageio.imread(parser.image_paths[index])
    image_height, image_width = image.shape[:2]

    mask = cv2.imread(parser.mask_paths[index], cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Cannot read mask: {parser.mask_paths[index]}")
    mask = mask > 127
    if mask.shape[:2] != (image_height, image_width):
        mask = cv2.resize(
            mask.astype(np.uint8),
            (image_width, image_height),
            interpolation=cv2.INTER_NEAREST,
        ).astype(bool)

    camera_id = parser.camera_ids[index]
    params = parser.params_dict[camera_id]
    if len(params) > 0:
        mapx = parser.mapx_dict[camera_id]
        mapy = parser.mapy_dict[camera_id]
        mask = cv2.remap(mask.astype(np.uint8), mapx, mapy, cv2.INTER_NEAREST).astype(bool)
        x, y, width, height = parser.roi_undist_dict[camera_id]
        mask = mask[y : y + height, x : x + width]
        camera_mask = parser.mask_dict[camera_id]
        if camera_mask is not None:
            mask = mask & camera_mask

    return mask


def score_gaussians_against_masks(
    means: np.ndarray,
    parser: Parser,
    min_mask_coverage: float,
) -> tuple[np.ndarray, np.ndarray, list[dict]]:
    num_gaussians = means.shape[0]
    inside_counts = np.zeros(num_gaussians, dtype=np.uint16)
    visible_counts = np.zeros(num_gaussians, dtype=np.uint16)
    frame_stats = []

    for index, (camtoworld, camera_id) in enumerate(zip(parser.camtoworlds, parser.camera_ids)):
        mask = load_aligned_mask(parser, index)
        mask_coverage = float(mask.mean())
        use_mask = mask_coverage >= min_mask_coverage
        if not use_mask:
            frame_stats.append(
                {
                    "image_name": parser.image_names[index],
                    "mask_coverage": mask_coverage,
                    "used": False,
                    "projected": 0,
                    "inside": 0,
                }
            )
            continue

        K = parser.Ks_dict[camera_id]
        worldtocam = np.linalg.inv(camtoworld)
        points_cam = means @ worldtocam[:3, :3].T + worldtocam[:3, 3]
        depths = points_cam[:, 2]
        projected_h = points_cam @ K.T
        xs = projected_h[:, 0] / depths
        ys = projected_h[:, 1] / depths

        height, width = mask.shape[:2]
        xis = np.rint(xs).astype(np.int64)
        yis = np.rint(ys).astype(np.int64)
        in_image = (
            (depths > 1e-6)
            & (xis >= 0)
            & (yis >= 0)
            & (xis < width)
            & (yis < height)
        )
        visible_counts += in_image.astype(np.uint16)

        projected_ids = np.nonzero(in_image)[0]
        inside = np.zeros(0, dtype=bool)
        if projected_ids.size > 0:
            inside = mask[yis[projected_ids], xis[projected_ids]]
            inside_counts[projected_ids] += inside.astype(np.uint16)

        frame_stats.append(
            {
                "image_name": parser.image_names[index],
                "mask_coverage": mask_coverage,
                "used": True,
                "projected": int(projected_ids.size),
                "inside": int(inside.sum()),
            }
        )

    return inside_counts, visible_counts, frame_stats


def build_keep_mask(
    inside_counts: np.ndarray,
    visible_counts: np.ndarray,
    opacities: np.ndarray,
    min_mask_observations: int,
    min_visible_observations: int,
    min_mask_ratio: float,
    min_opacity: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mask_ratios = np.divide(
        inside_counts,
        visible_counts,
        out=np.zeros(inside_counts.shape, dtype=np.float32),
        where=visible_counts > 0,
    )
    opacity_probs = sigmoid(opacities.reshape(-1))
    keep = (
        (visible_counts >= min_visible_observations)
        & (inside_counts >= min_mask_observations)
        & (mask_ratios >= min_mask_ratio)
        & (opacity_probs >= min_opacity)
    )
    return keep, mask_ratios, opacity_probs


def write_pruned_ply(source_ply: PlyData, keep: np.ndarray, output_path: Path) -> None:
    elements = []
    for element in source_ply.elements:
        data = element.data[keep] if element.name == "vertex" else element.data
        elements.append(
            PlyElement.describe(
                data,
                element.name,
                comments=getattr(element, "comments", []),
            )
        )
    pruned_ply = PlyData(
        elements,
        text=source_ply.text,
        byte_order=source_ply.byte_order,
        comments=source_ply.comments,
        obj_info=source_ply.obj_info,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pruned_ply.write(output_path)


def write_stats(
    path: Path,
    *,
    source_count: int,
    kept_count: int,
    inside_counts: np.ndarray,
    visible_counts: np.ndarray,
    mask_ratios: np.ndarray,
    opacity_probs: np.ndarray,
    keep: np.ndarray,
    frame_stats: list[dict],
    args: argparse.Namespace,
):
    quantiles = [0.0, 0.01, 0.05, 0.5, 0.95, 0.99, 1.0]
    stats = {
        "source_count": source_count,
        "kept_count": kept_count,
        "removed_count": source_count - kept_count,
        "thresholds": {
            "min_mask_observations": args.min_mask_observations,
            "min_visible_observations": args.min_visible_observations,
            "min_mask_ratio": args.min_mask_ratio,
            "min_opacity": args.min_opacity,
            "min_mask_coverage": args.min_mask_coverage,
        },
        "visible_count_quantiles": {
            str(q): float(np.quantile(visible_counts, q)) for q in quantiles
        },
        "inside_count_quantiles": {
            str(q): float(np.quantile(inside_counts, q)) for q in quantiles
        },
        "mask_ratio_quantiles": {
            str(q): float(np.quantile(mask_ratios, q)) for q in quantiles
        },
        "opacity_probability_quantiles": {
            str(q): float(np.quantile(opacity_probs, q)) for q in quantiles
        },
        "kept_mask_ratio_quantiles": {
            str(q): float(np.quantile(mask_ratios[keep], q)) for q in quantiles
        }
        if kept_count
        else {},
        "removed_mask_ratio_quantiles": {
            str(q): float(np.quantile(mask_ratios[~keep], q)) for q in quantiles
        }
        if kept_count < source_count
        else {},
        "used_frames": int(sum(frame["used"] for frame in frame_stats)),
        "skipped_frames": int(sum(not frame["used"] for frame in frame_stats)),
        "frame_stats": frame_stats,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2), encoding="utf-8")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Prune exported Gaussian PLY files by multi-view foreground-mask consistency."
    )
    parser.add_argument("--input-ply", required=True, help="Input 2DGS/3DGS Gaussian PLY.")
    parser.add_argument("--data-dir", required=True, help="COLMAP/GS dataset directory.")
    parser.add_argument("--mask-dir", required=True, help="Mask folder, relative to data-dir or absolute.")
    parser.add_argument("--output-ply", required=True, help="Output pruned Gaussian PLY.")
    parser.add_argument("--stats-path", default=None, help="Optional JSON stats path.")
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--min-mask-observations", type=int, default=3)
    parser.add_argument("--min-visible-observations", type=int, default=1)
    parser.add_argument("--min-mask-ratio", type=float, default=0.75)
    parser.add_argument("--min-opacity", type=float, default=0.0, help="Threshold after sigmoid(opacity).")
    parser.add_argument(
        "--min-mask-coverage",
        type=float,
        default=0.0,
        help="Skip frames whose foreground mask coverage is below this fraction.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    input_ply = Path(args.input_ply).resolve()
    data_dir = Path(args.data_dir).resolve()
    mask_dir = Path(args.mask_dir).resolve()
    output_ply = Path(args.output_ply).resolve()
    stats_path = (
        Path(args.stats_path).resolve()
        if args.stats_path
        else output_ply.with_suffix(".stats.json")
    )

    source_ply, means, opacities = load_gaussian_ply(input_ply)
    parser = Parser(
        data_dir=str(data_dir),
        factor=1,
        normalize=False,
        test_every=args.test_every,
        mask_dir=str(mask_dir),
    )

    inside_counts, visible_counts, frame_stats = score_gaussians_against_masks(
        means,
        parser,
        min_mask_coverage=args.min_mask_coverage,
    )
    keep, mask_ratios, opacity_probs = build_keep_mask(
        inside_counts,
        visible_counts,
        opacities,
        min_mask_observations=args.min_mask_observations,
        min_visible_observations=args.min_visible_observations,
        min_mask_ratio=args.min_mask_ratio,
        min_opacity=args.min_opacity,
    )

    write_pruned_ply(source_ply, keep, output_ply)

    write_stats(
        stats_path,
        source_count=int(keep.shape[0]),
        kept_count=int(keep.sum()),
        inside_counts=inside_counts,
        visible_counts=visible_counts,
        mask_ratios=mask_ratios,
        opacity_probs=opacity_probs,
        keep=keep,
        frame_stats=frame_stats,
        args=args,
    )
    print(
        json.dumps(
            {
                "source_count": int(keep.shape[0]),
                "kept_count": int(keep.sum()),
                "removed_count": int((~keep).sum()),
                "input_ply": str(input_ply),
                "output_ply": str(output_ply),
                "stats_path": str(stats_path),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
