import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def list_images(image_dir: Path):
    return sorted([p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_EXTENSIONS])


def slice_images(image_paths, start_index: int, end_index: int | None, max_frames: int | None):
    if end_index is None:
        end_index = len(image_paths)
    selected = image_paths[start_index:end_index]
    if max_frames is not None:
        selected = selected[:max_frames]
    return selected


def iter_chunks(items, chunk_size: int, chunk_step: int | None = None):
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_step is None:
        chunk_step = chunk_size
    if chunk_step <= 0:
        raise ValueError(f"chunk_step must be positive, got {chunk_step}")
    for start in range(0, len(items), chunk_step):
        yield start, items[start:start + chunk_size]


def prepare_video_frames(image_paths, frame_dir: Path):
    frame_dir.mkdir(parents=True, exist_ok=True)
    frame_to_source = {}
    for idx, image_path in enumerate(image_paths):
        frame_path = frame_dir / f"{idx:06d}{image_path.suffix.lower()}"
        shutil.copy2(image_path, frame_path)
        frame_to_source[idx] = image_path.name
    return frame_to_source


def make_clean_dir(path: Path):
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def cleanup_work_dir(work_dir: Path, protected_paths=()):
    if not work_dir.exists():
        return
    protected_paths = {
        Path("/").resolve(),
        Path.cwd().resolve(),
        Path.home().resolve(),
        *(Path(path).resolve() for path in protected_paths if path is not None),
    }
    resolved = work_dir.resolve()
    if resolved in protected_paths:
        raise ValueError(f"Refusing to remove unsafe SAM3 work directory: {resolved}")
    shutil.rmtree(resolved)
    print(f"Removed SAM3 work dir: {resolved}", flush=True)


def output_masks_to_numpy(outputs):
    for key in ["out_binary_masks", "binary_masks", "masks"]:
        if key in outputs:
            masks = outputs[key]
            break
    else:
        return None

    if hasattr(masks, "detach"):
        masks = masks.detach().cpu().numpy()
    else:
        masks = np.asarray(masks)

    masks = np.squeeze(masks)
    if masks.ndim == 2:
        masks = masks[None, ...]
    if masks.ndim == 4:
        masks = np.squeeze(masks, axis=1) if masks.shape[1] == 1 else masks[:, 0]
    return masks > 0


def merge_prompt_outputs(outputs_by_prompt):
    merged = None
    for outputs in outputs_by_prompt:
        masks = output_masks_to_numpy(outputs)
        if masks is None or masks.size == 0:
            continue
        mask = np.any(masks, axis=0)
        merged = mask if merged is None else np.logical_or(merged, mask)
    return merged


def empty_mask_for_image(image_dir: Path, source_name: str):
    source_image = Image.open(image_dir / source_name)
    return np.zeros((source_image.height, source_image.width), dtype=bool)


def is_empty_mask(mask) -> bool:
    return mask is None or not bool(np.asarray(mask).any())


def mask_stats(mask):
    mask = np.asarray(mask, dtype=bool)
    area = float(mask.mean())
    if not mask.any():
        return {
            "area": area,
            "bbox_area": 0.0,
            "num_components": 0,
            "largest_component_frac": 0.0,
        }

    ys, xs = np.where(mask)
    height, width = mask.shape[:2]
    bbox_area = float(((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1)) / (height * width))
    num_labels, _, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    if num_labels <= 1:
        return {
            "area": area,
            "bbox_area": bbox_area,
            "num_components": 0,
            "largest_component_frac": 0.0,
        }
    component_areas = stats[1:, cv2.CC_STAT_AREA].astype(np.float64)
    return {
        "area": area,
        "bbox_area": bbox_area,
        "num_components": int(component_areas.size),
        "largest_component_frac": float(component_areas.max() / max(component_areas.sum(), 1.0)),
    }


def quality_score(mask, min_area: float = 0.03, max_area: float = 0.65):
    stats = mask_stats(mask)
    area = stats["area"]
    if area <= 0.0:
        return -1.0, stats

    if area < min_area:
        score = 0.35 * area / max(min_area, 1e-6)
    elif area > max_area:
        score = max(0.0, 1.0 - (area - max_area) / max(max_area, 1e-6))
    else:
        score = 1.0

    if stats["num_components"] > 1 and stats["largest_component_frac"] < 0.70:
        score *= max(0.55, stats["largest_component_frac"])
    if stats["bbox_area"] > 0.95 and area < 0.25:
        score *= 0.75
    score += min(area / 0.25, 1.0) * 0.15
    return float(score), stats


def save_mask(mask, source_name: str, output_dir: Path, overlay_dir: Path | None, image_dir: Path):
    output_path = output_dir / (Path(source_name).stem + ".png")
    output_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), (mask.astype(np.uint8) * 255))

    if overlay_dir is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)
        image = cv2.imread(str(image_dir / source_name), cv2.IMREAD_COLOR)
        if image is not None:
            if mask.shape[:2] != image.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
            overlay = image.copy()
            overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array([40, 220, 80])).astype(np.uint8)
            cv2.imwrite(str(overlay_dir / (Path(source_name).stem + ".jpg")), overlay)


def run_sam3_video_session(
    predictor,
    image_dir: Path,
    image_paths,
    prompts,
    frame_dir: Path,
    anchor_frame_index: int = 0,
):
    make_clean_dir(frame_dir)
    frame_to_source = prepare_video_frames(image_paths, frame_dir)
    outputs_by_frame = {}
    for prompt in prompts:
        response = predictor.handle_request(
            request={
                "type": "start_session",
                "resource_path": str(frame_dir),
            }
        )
        session_id = response["session_id"]
        try:
            response = predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": anchor_frame_index,
                    "text": prompt,
                }
            )
            frame_index = int(response["frame_index"])
            outputs_by_frame.setdefault(frame_index, []).append(response["outputs"])

            for response in predictor.handle_stream_request(
                request={
                    "type": "propagate_in_video",
                    "session_id": session_id,
                }
            ):
                frame_index = int(response["frame_index"])
                outputs_by_frame.setdefault(frame_index, []).append(response["outputs"])
        finally:
            predictor.handle_request(request={"type": "close_session", "session_id": session_id})

    masks_by_name = {}
    for frame_index, source_name in frame_to_source.items():
        mask = merge_prompt_outputs(outputs_by_frame.get(frame_index, []))
        if mask is None:
            mask = empty_mask_for_image(image_dir, source_name)
        masks_by_name[source_name] = mask
    return masks_by_name


def run_sam3_anchor_prompt(
    predictor,
    image_dir: Path,
    image_path: Path,
    prompts,
    frame_dir: Path,
):
    make_clean_dir(frame_dir)
    prepare_video_frames([image_path], frame_dir)
    response = predictor.handle_request(
        request={
            "type": "start_session",
            "resource_path": str(frame_dir),
        }
    )
    session_id = response["session_id"]
    try:
        outputs_by_prompt = []
        for prompt in prompts:
            response = predictor.handle_request(
                request={
                    "type": "add_prompt",
                    "session_id": session_id,
                    "frame_index": 0,
                    "text": prompt,
                }
            )
            outputs_by_prompt.append(response["outputs"])

        mask = merge_prompt_outputs(outputs_by_prompt)
        if mask is None:
            mask = empty_mask_for_image(image_dir, image_path.name)
        return mask
    finally:
        predictor.handle_request(request={"type": "close_session", "session_id": session_id})


def fill_empty_masks_with_video_prompts(
    predictor,
    image_dir: Path,
    image_paths,
    prompts,
    work_dir: Path,
):
    work_dir.mkdir(parents=True, exist_ok=True)
    ordered_names = [path.name for path in image_paths]

    print("[sam3_video] pass 0 from frame 0", flush=True)
    masks_by_name = run_sam3_video_session(
        predictor,
        image_dir,
        image_paths,
        prompts,
        work_dir / "pass_00000_from_00000_frames",
        anchor_frame_index=0,
    )

    idx = 0
    pass_id = 1
    while idx < len(image_paths):
        name = ordered_names[idx]
        if not is_empty_mask(masks_by_name[name]):
            idx += 1
            continue

        empty_run_start = idx
        while idx < len(image_paths) and is_empty_mask(masks_by_name[ordered_names[idx]]):
            idx += 1
        empty_run_end = idx
        idx = empty_run_start

        print(f"[sam3_video] empty mask at frame {idx} ({name}); refilling from this frame", flush=True)
        anchor_mask = run_sam3_anchor_prompt(
            predictor,
            image_dir,
            image_paths[idx],
            prompts,
            work_dir / f"pass_{pass_id:05d}_from_{idx:05d}_anchor",
        )
        if is_empty_mask(anchor_mask):
            print(
                f"[sam3_video] prompt on frame {idx} ({name}) returned empty; "
                f"skipping propagation and {empty_run_end - empty_run_start} adjacent empty frames",
                flush=True,
            )
            idx = empty_run_end
            pass_id += 1
            continue

        masks_by_name[name] = anchor_mask
        suffix_paths = image_paths[idx:]
        refill_masks = run_sam3_video_session(
            predictor,
            image_dir,
            suffix_paths,
            prompts,
            work_dir / f"pass_{pass_id:05d}_from_{idx:05d}_frames",
            anchor_frame_index=0,
        )

        updated_names = []
        filled_names = []
        quality_replaced_names = []
        for path in suffix_paths:
            suffix_name = path.name
            refill_mask = refill_masks.get(suffix_name)
            if is_empty_mask(refill_mask):
                continue
            current_mask = masks_by_name[suffix_name]
            current_score, _ = quality_score(current_mask)
            refill_score, _ = quality_score(refill_mask)
            if refill_score <= current_score:
                continue

            was_empty = is_empty_mask(current_mask)
            masks_by_name[suffix_name] = refill_mask
            updated_names.append(suffix_name)
            if was_empty:
                filled_names.append(suffix_name)
            else:
                quality_replaced_names.append(suffix_name)

        print(
            f"[sam3_video] pass {pass_id} updated {len(updated_names)} masks "
            f"({len(filled_names)} empty, {len(quality_replaced_names)} higher-quality replacements)",
            flush=True,
        )
        pass_id += 1

        skipped_empty_count = 0
        for skipped_idx in range(empty_run_start + 1, empty_run_end):
            skipped_name = ordered_names[skipped_idx]
            if is_empty_mask(masks_by_name[skipped_name]):
                skipped_empty_count += 1
        if skipped_empty_count:
            print(
                f"[sam3_video] skipping {skipped_empty_count} adjacent empty frames "
                f"after refill from frame {empty_run_start}",
                flush=True,
            )
        idx = empty_run_end

    return masks_by_name


def run_sam3_video(
    image_dir: Path,
    output_dir: Path,
    prompts,
    overlay_dir: Path | None,
    checkpoint_path: str | None,
    work_dir: Path,
    chunk_size: int = 500,
    chunk_step: int | None = None,
    image_paths=None,
):
    from sam3.model_builder import build_sam3_video_predictor

    if image_paths is None:
        image_paths = list_images(image_dir)

    model_kwargs = {}
    if checkpoint_path is not None:
        model_kwargs = {"checkpoint_path": checkpoint_path}
    predictor = build_sam3_video_predictor(**model_kwargs)
    try:
        for chunk_id, (chunk_start, chunk_paths) in enumerate(iter_chunks(image_paths, chunk_size, chunk_step)):
            chunk_end = chunk_start + len(chunk_paths)
            chunk_work_dir = work_dir / f"chunk_{chunk_id:05d}_{chunk_start:06d}_{chunk_end - 1:06d}"
            print(
                f"[sam3_video] chunk {chunk_id} frames {chunk_start}-{chunk_end - 1} "
                f"({len(chunk_paths)} frames, step={chunk_step or chunk_size})",
                flush=True,
            )
            masks_by_name = fill_empty_masks_with_video_prompts(
                predictor,
                image_dir,
                chunk_paths,
                prompts,
                chunk_work_dir,
            )
            for image_path in chunk_paths:
                save_mask(masks_by_name[image_path.name], image_path.name, output_dir, overlay_dir, image_dir)
    finally:
        if hasattr(predictor, "shutdown"):
            predictor.shutdown()


def parse_args():
    parser = argparse.ArgumentParser(description="Generate robot foreground masks with SAM3 video propagation.")
    parser.add_argument("--image-dir", required=True, help="Input image folder.")
    parser.add_argument("--output-dir", required=True, help="Output binary mask folder.")
    parser.add_argument("--overlay-dir", default=None, help="Optional overlay preview folder.")
    parser.add_argument("--prompt", action="append", default=["robot"], help="Text prompt. Can be passed multiple times.")
    parser.add_argument("--checkpoint-path", default=None, help="Optional local SAM3 checkpoint path, e.g. sam3.pt.")
    parser.add_argument("--start-index", type=int, default=0, help="First image index to process.")
    parser.add_argument("--end-index", type=int, default=None, help="Exclusive image index to process.")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional maximum number of frames to process.")
    parser.add_argument("--chunk-size", type=int, default=500, help="Number of frames to process per SAM3 chunk.")
    parser.add_argument(
        "--chunk-step",
        type=int,
        default=None,
        help="Frame stride between consecutive chunks. Default: chunk-size (no overlap). "
             "Example: --chunk-size 3 --chunk-step 1 processes 0-2, then 1-3.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    image_dir = Path(args.image_dir).resolve()
    output_dir = Path(args.output_dir).resolve()
    overlay_dir = Path(args.overlay_dir).resolve() if args.overlay_dir else None
    work_dir = output_dir.parent / "sam3_work" / output_dir.name
    prompts = args.prompt
    image_paths = slice_images(
        list_images(image_dir),
        start_index=args.start_index,
        end_index=args.end_index,
        max_frames=args.max_frames,
    )
    assert image_paths is not None

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = str(Path(args.checkpoint_path).resolve()) if args.checkpoint_path else None
    run_sam3_video(
        image_dir,
        output_dir,
        prompts,
        overlay_dir,
        checkpoint_path,
        work_dir,
        args.chunk_size,
        args.chunk_step,
        image_paths,
    )
    print(f"Wrote SAM3 masks to {output_dir}")

    cleanup_work_dir(work_dir, protected_paths=[image_dir, output_dir, output_dir.parent, overlay_dir])
    work_dir.parent.rmdir()


if __name__ == "__main__":
    main()
