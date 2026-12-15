import argparse
import shutil
import struct
from pathlib import Path

import cv2
import numpy as np
from plyfile import PlyData, PlyElement
from pycolmap import SceneManager


INVALID_POINT3D = np.iinfo(np.uint64).max
CAMERA_MODEL_PARAM_COUNTS = {
    0: 3,
    1: 4,
    2: 4,
    3: 5,
    4: 8,
    5: 8,
    6: 12,
    7: 5,
    8: 4,
    9: 5,
    10: 12,
}


def resolve_mask(mask_dir: Path, image_name: str) -> Path:
    candidates = [
        image_name,
        Path(image_name).with_suffix(".png").as_posix(),
        Path(image_name).name,
        Path(image_name).with_suffix(".png").name,
        Path(image_name).name + ".png",
    ]
    for candidate in candidates:
        path = mask_dir / candidate
        if path.exists():
            return path
    raise FileNotFoundError(f"Cannot find mask for {image_name} in {mask_dir}")


def load_masks(mask_dir: Path, images):
    masks = {}
    for image_id, image in images.items():
        mask = cv2.imread(str(resolve_mask(mask_dir, image.name)), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"Cannot read mask for {image.name}")
        masks[image_id] = mask > 127
    return masks


def observation_inside_mask(image, camera, mask, point2d_idx: int) -> bool:
    if point2d_idx >= len(image.points2D):
        return False
    x, y = image.points2D[point2d_idx]
    h, w = mask.shape[:2]
    mx = int(round(float(x) * w / float(camera.width)))
    my = int(round(float(y) * h / float(camera.height)))
    if mx < 0 or my < 0 or mx >= w or my >= h:
        return False
    return bool(mask[my, mx])


def compute_valid_points(manager, masks, min_mask_observations: int, min_mask_ratio: float):
    valid_point_ids = set()
    for point3d_id, track in manager.point3D_id_to_images.items():
        inside = 0
        total = 0
        for image_id, point2d_idx in track:
            image_id = int(image_id)
            image = manager.images.get(image_id)
            mask = masks.get(image_id)
            if image is None or mask is None:
                continue
            total += 1
            camera = manager.cameras[image.camera_id]
            if observation_inside_mask(image, camera, mask, int(point2d_idx)):
                inside += 1
        ratio = inside / total if total else 0.0
        keep = inside >= min_mask_observations and ratio >= min_mask_ratio
        if keep:
            valid_point_ids.add(int(point3d_id))
    return valid_point_ids


def write_cameras_binary(path: Path, cameras):
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(cameras)))
        for camera_id, camera in cameras.items():
            camera_type = int(camera.camera_type)
            params = np.asarray(camera.get_params(), dtype=np.float64)
            expected = CAMERA_MODEL_PARAM_COUNTS[camera_type]
            if len(params) != expected:
                raise ValueError(f"Camera {camera_id} type {camera_type} expected {expected} params, got {len(params)}")
            fid.write(struct.pack("<iiQQ", int(camera_id), camera_type, int(camera.width), int(camera.height)))
            fid.write(struct.pack("<" + "d" * len(params), *params.tolist()))


def write_images_binary(path: Path, images):
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(images)))
        for image_id, image in images.items():
            fid.write(struct.pack("<i", int(image_id)))
            fid.write(np.asarray(image.q.q, dtype=np.float64).tobytes())
            fid.write(np.asarray(image.tvec, dtype=np.float64).tobytes())
            fid.write(struct.pack("<i", int(image.camera_id)))
            fid.write(image.name.encode("utf-8") + b"\x00")
            fid.write(struct.pack("<Q", len(image.points2D)))
            point_ids = image.point3D_ids.astype(np.int64, copy=False)
            for (x, y), point_id in zip(image.points2D, point_ids):
                fid.write(struct.pack("<ddq", float(x), float(y), int(point_id)))


def write_points3d_binary(path: Path, manager, valid_point_ids):
    with path.open("wb") as fid:
        fid.write(struct.pack("<Q", len(valid_point_ids)))
        for point3d_id, point_idx in manager.point3D_id_to_point3D_idx.items():
            point3d_id = int(point3d_id)
            if point3d_id not in valid_point_ids:
                continue
            track = manager.point3D_id_to_images[point3d_id]
            fid.write(struct.pack("<Q", point3d_id))
            fid.write(np.asarray(manager.points3D[point_idx], dtype=np.float64).tobytes())
            fid.write(np.asarray(manager.point3D_colors[point_idx], dtype=np.uint8).tobytes())
            fid.write(struct.pack("<d", float(manager.point3D_errors[point_idx])))
            fid.write(struct.pack("<Q", len(track)))
            for image_id, point2d_idx in track:
                fid.write(struct.pack("<ii", int(image_id), int(point2d_idx)))


def write_sparse_ply(path: Path, manager, valid_point_ids):
    rows = []
    for point3d_id, point_idx in manager.point3D_id_to_point3D_idx.items():
        if int(point3d_id) not in valid_point_ids:
            continue
        xyz = manager.points3D[point_idx]
        rgb = manager.point3D_colors[point_idx]
        rows.append((xyz[0], xyz[1], xyz[2], rgb[0], rgb[1], rgb[2]))
    dtype = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("red", "u1"), ("green", "u1"), ("blue", "u1")]
    vertex = np.array(rows, dtype=dtype)
    path.parent.mkdir(parents=True, exist_ok=True)
    PlyData([PlyElement.describe(vertex, "vertex")]).write(path)


def rewrite_image_observations(manager, valid_point_ids):
    invalid = np.uint64(INVALID_POINT3D)
    for image in manager.images.values():
        point_ids = image.point3D_ids.copy()
        keep = np.isin(point_ids.astype(np.uint64, copy=False), np.fromiter(valid_point_ids, dtype=np.uint64))
        point_ids[~keep] = invalid
        image.point3D_ids = point_ids


def copy_asset(src: Path, dst: Path):
    if dst.exists() or dst.is_symlink():
        return
    if src.is_dir():
        shutil.copytree(src, dst)
    else:
        shutil.copy2(src, dst)


def prepare_output_dataset(
    data_dir: Path,
    output_data_dir: Path,
):
    if output_data_dir.exists() and any(output_data_dir.iterdir()):
        raise FileExistsError(f"{output_data_dir} already exists and is not empty. Move or remove it before rerunning.")
    output_data_dir.mkdir(parents=True, exist_ok=True)
    for name in ["images"]:
        src = data_dir / name
        if src.exists():
            copy_asset(src, output_data_dir / name)


def parse_args():
    parser = argparse.ArgumentParser(description="Filter COLMAP sparse points with foreground masks.")
    parser.add_argument("--data-dir", required=True, help="Original COLMAP/GS dataset directory.")
    parser.add_argument("--mask-dir", required=True, help="Directory containing binary foreground masks.")
    parser.add_argument("--output-data-dir", required=True, help="Output dataset directory for robot-only training.")
    parser.add_argument("--min-mask-observations", type=int, default=2)
    parser.add_argument("--min-mask-ratio", type=float, default=0.5)
    return parser.parse_args()


def main():
    args = parse_args()
    data_dir = Path(args.data_dir).resolve()
    mask_dir = Path(args.mask_dir).resolve()
    output_data_dir = Path(args.output_data_dir).resolve()

    manager = SceneManager(str(data_dir / "sparse" / "0"), image_path=str(data_dir / "images"))
    manager.load_cameras()
    manager.load_images()
    manager.load_points3D()

    masks = load_masks(mask_dir, manager.images)
    valid_point_ids = compute_valid_points(
        manager,
        masks,
        min_mask_observations=args.min_mask_observations,
        min_mask_ratio=args.min_mask_ratio,
    )
    rewrite_image_observations(manager, valid_point_ids)
    prepare_output_dataset(data_dir, output_data_dir)

    sparse_dir = output_data_dir / "sparse" / "0"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    write_cameras_binary(sparse_dir / "cameras.bin", manager.cameras)
    write_images_binary(sparse_dir / "images.bin", manager.images)
    write_points3d_binary(sparse_dir / "points3D.bin", manager, valid_point_ids)
    write_sparse_ply(sparse_dir / "points3D.ply", manager, valid_point_ids)

    source_points = len(manager.point3D_id_to_point3D_idx)
    print(f"Parameters: min_mask_observations={args.min_mask_observations}, min_mask_ratio={args.min_mask_ratio}")
    print(f"Kept points: {len(valid_point_ids)} / {source_points}")


if __name__ == "__main__":
    main()
