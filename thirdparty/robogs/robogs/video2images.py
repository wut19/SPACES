import argparse
from fractions import Fraction
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Tuple

SCALES = (1, 2, 4, 8)


def run_command(args: list[str]) -> None:
    print(shlex.join(args), flush=True)
    subprocess.run(args, check=True)


def get_num_frames_in_video(video_path: Path) -> int:
    result = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames,duration,avg_frame_rate",
            "-of",
            "default=noprint_wrappers=1",
            str(video_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    values = {}
    for line in result.stdout.splitlines():
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key] = value

    nb_frames = values.get("nb_frames")
    if nb_frames and nb_frames != "N/A":
        return int(nb_frames)

    duration = values.get("duration")
    avg_frame_rate = values.get("avg_frame_rate")
    if duration and duration != "N/A" and avg_frame_rate and avg_frame_rate != "0/0":
        return max(1, int(round(float(duration) * float(Fraction(avg_frame_rate)))))

    raise RuntimeError(f"Could not read frame count from video: {video_path}")


def count_extracted_frames(image_dir: Path) -> int:
    if not image_dir.exists():
        return 0
    return sum(1 for path in image_dir.glob("frame_*.png") if path.is_file())


def convert_video_to_images(
    video_path: Path,
    image_dir: Path,
    num_frames_target: int,
    crop_factor: Tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0),
    image_prefix: str = "frame_",
    keep_image_dir: bool = False,
) -> int:
    if not video_path.exists():
        raise FileNotFoundError(f"Video does not exist: {video_path}")

    scale_dirs = [image_dir if scale == 1 else image_dir.parent / f"images_{scale}" for scale in SCALES]
    if not keep_image_dir:
        for scale_dir in scale_dirs:
            shutil.rmtree(scale_dir, ignore_errors=True)
    for scale_dir in scale_dirs:
        scale_dir.mkdir(exist_ok=True, parents=True)

    num_frames = get_num_frames_in_video(video_path)
    if num_frames_target <= 0:
        spacing = 1
    else:
        spacing = max(1, num_frames // num_frames_target)

    crop_cmd = ""
    if crop_factor != (0.0, 0.0, 0.0, 0.0):
        height = 1 - crop_factor[0] - crop_factor[1]
        width = 1 - crop_factor[2] - crop_factor[3]
        start_x = crop_factor[2]
        start_y = crop_factor[0]
        crop_cmd = f"crop=w=iw*{width}:h=ih*{height}:x=iw*{start_x}:y=ih*{start_y},"

    select_cmd = f"thumbnail={spacing},setpts=N/TB," if spacing > 1 else ""
    downscale_chain = (
        f"split={len(SCALES)}"
        + "".join([f"[t{i}]" for i in range(len(SCALES))])
        + ";"
        + ";".join([f"[t{i}]scale=iw/{scale}:ih/{scale}[out{i}]" for i, scale in enumerate(SCALES)])
    )
    scale_paths = [scale_dir / f"{image_prefix}%05d.png" for scale_dir in scale_dirs]

    args = [
        "ffmpeg",
        "-hide_banner",
        "-y",
        "-i",
        str(video_path),
        "-vsync",
        "vfr",
        "-filter_complex",
        f"{select_cmd}{crop_cmd}{downscale_chain}",
    ]
    for i, scale_path in enumerate(scale_paths):
        args.extend(["-map", f"[out{i}]", str(scale_path)])
    run_command(args)

    written = count_extracted_frames(image_dir)
    if written == 0:
        raise RuntimeError(f"No frames extracted from video: {video_path}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract video frames and fixed downscale images with ffmpeg.")
    parser.add_argument("--video", required=True, help="Input video path.")
    parser.add_argument("--output", required=True, help="Output dataset directory.")
    parser.add_argument("--num-frames", type=int, default=0, help="Frame count to sample. <=0 extracts all frames.")
    args = parser.parse_args()

    video_path = Path(args.video).expanduser().resolve()
    output_dir = Path(args.output).expanduser().resolve()
    image_dir = output_dir / "images"
    written = convert_video_to_images(video_path, image_dir, args.num_frames)
    output_names = ", ".join([str(image_dir if scale == 1 else output_dir / f"images_{scale}") for scale in SCALES])
    print(f"Extracted {written} frames to {output_names}", flush=True)


if __name__ == "__main__":
    main()
