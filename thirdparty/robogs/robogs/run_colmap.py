import argparse
import shlex
import shutil
import subprocess
import struct
from pathlib import Path


def run_command(args: list[str]) -> None:
    print(shlex.join(args), flush=True)
    subprocess.run(args, check=True)


def select_colmap_option(command: str, options: tuple[str, ...]) -> str:
    result = subprocess.run(
        ["colmap", command, "-h"],
        check=False,
        capture_output=True,
        text=True,
    )
    help_text = result.stdout + result.stderr
    for option in options:
        if option in help_text:
            return option
    raise RuntimeError(f"COLMAP {command} does not support any of: {', '.join(options)}")


def read_colmap_image_count(model_dir: Path) -> int:
    images_bin = model_dir / "images.bin"
    if not images_bin.exists():
        return 0
    with images_bin.open("rb") as fid:
        raw = fid.read(8)
    if len(raw) != 8:
        return 0
    return int(struct.unpack("<Q", raw)[0])


def select_largest_sparse_model(sparse_dir: Path) -> Path:
    candidates = [path for path in sparse_dir.iterdir() if path.is_dir()]
    if not candidates:
        raise RuntimeError(f"COLMAP mapper did not write any sparse models in {sparse_dir}")
    ranked = sorted(
        ((read_colmap_image_count(path), path) for path in candidates),
        key=lambda item: item[0],
        reverse=True,
    )
    image_count, model_dir = ranked[0]
    if image_count <= 0:
        raise RuntimeError(f"No registered images found in sparse models under {sparse_dir}")
    print(f"Selected sparse model {model_dir} with {image_count} registered images", flush=True)
    return model_dir


def normalize_sparse_dir(output_dir: Path) -> None:
    sparse_dir = output_dir / "sparse"
    sparse0_dir = sparse_dir / "0"
    sparse0_dir.mkdir(parents=True, exist_ok=True)

    for name in ["cameras.bin", "images.bin", "points3D.bin", "cameras.txt", "images.txt", "points3D.txt"]:
        src = sparse_dir / name
        dst = sparse0_dir / name
        if src.exists() and not dst.exists():
            shutil.move(str(src), str(dst))


def run_colmap(input_dir: Path, output_dir: Path) -> None:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input image directory does not exist: {input_dir}")
    if not any(path.is_file() for path in input_dir.iterdir()):
        raise RuntimeError(f"Input image directory has no files: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    workspace_dir = output_dir / "workspace"
    copied_input_dir = workspace_dir / "input"
    database_path = workspace_dir / "database.db"
    distorted_sparse_dir = workspace_dir / "distorted" / "sparse"

    shutil.rmtree(workspace_dir, ignore_errors=True)
    copied_input_dir.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(input_dir, copied_input_dir)
    distorted_sparse_dir.mkdir(parents=True, exist_ok=True)

    feature_gpu_option = select_colmap_option(
        "feature_extractor",
        ("--FeatureExtraction.use_gpu", "--SiftExtraction.use_gpu"),
    )
    matching_gpu_option = select_colmap_option(
        "exhaustive_matcher",
        ("--FeatureMatching.use_gpu", "--SiftMatching.use_gpu"),
    )

    run_command(
        [
            "colmap",
            "feature_extractor",
            "--database_path",
            str(database_path),
            "--image_path",
            str(copied_input_dir),
            "--ImageReader.single_camera",
            "1",
            "--ImageReader.camera_model",
            "OPENCV",
            feature_gpu_option,
            "1",
        ]
    )
    run_command(
        [
            "colmap",
            "exhaustive_matcher",
            "--database_path",
            str(database_path),
            matching_gpu_option,
            "1",
        ]
    )
    run_command(
        [
            "colmap",
            "mapper",
            "--database_path",
            str(database_path),
            "--image_path",
            str(copied_input_dir),
            "--output_path",
            str(distorted_sparse_dir),
            "--Mapper.ba_global_function_tolerance",
            "0.000001",
        ]
    )

    model_dir = select_largest_sparse_model(distorted_sparse_dir)
    run_command(
        [
            "colmap",
            "image_undistorter",
            "--image_path",
            str(copied_input_dir),
            "--input_path",
            str(model_dir),
            "--output_path",
            str(output_dir),
            "--output_type",
            "COLMAP",
        ]
    )

    normalize_sparse_dir(output_dir)

    sparse0_dir = output_dir / "sparse" / "0"
    if (sparse0_dir / "points3D.bin").exists():
        run_command(
            [
                "colmap",
                "model_converter",
                "--input_path",
                str(sparse0_dir),
                "--output_path",
                str(sparse0_dir / "points3D.ply"),
                "--output_type",
                "PLY",
            ]
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run COLMAP from an existing image directory.")
    parser.add_argument("--input", required=True, help="Input image directory.")
    parser.add_argument("--output", required=True, help="Output COLMAP dataset directory.")
    args = parser.parse_args()

    run_colmap(
        input_dir=Path(args.input).expanduser().resolve(),
        output_dir=Path(args.output).expanduser().resolve(),
    )
    print(f"COLMAP dataset ready: {Path(args.output).expanduser().resolve()}", flush=True)


if __name__ == "__main__":
    main()
