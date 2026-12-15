"""
Segment objects in a video using SAM3 text-prompted detection + propagation.
Supports multiple text prompts for detecting different objects.
Outputs overlay frames, binary masks, and a composited video.

Usage:
  python scripts/segment_video.py \
    --video video/rightImg.mp4 \
    --text_prompt "hand" "robotic hand" \
    --checkpoint /path/to/sam3.pt \
    --output_dir video/output
"""

import argparse
import os
import shutil

import cv2
import numpy as np
import torch


MASK_COLORS = [
    (0, 255, 0),    # green
    (255, 100, 0),  # orange
    (0, 150, 255),  # blue
    (255, 0, 255),  # magenta
    (255, 255, 0),  # yellow
    (0, 255, 255),  # cyan
    (255, 0, 0),    # red
    (128, 255, 0),  # lime
]


def extract_frames(video_path, output_dir):
    if os.path.exists(output_dir) and len(os.listdir(output_dir)) > 0:
        n = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
        print(f"Reusing {n} existing frames in {output_dir}")
        return n
    os.makedirs(output_dir, exist_ok=True)
    cap = cv2.VideoCapture(video_path)
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imwrite(os.path.join(output_dir, f"{idx:05d}.jpg"), frame)
        idx += 1
    cap.release()
    print(f"Extracted {idx} frames to {output_dir}")
    return idx


def load_frame(frame_dir, frame_idx):
    return cv2.cvtColor(
        cv2.imread(os.path.join(frame_dir, f"{frame_idx:05d}.jpg")),
        cv2.COLOR_BGR2RGB,
    )


def render_multi_overlay(frame_rgb, masks_by_obj, alpha=0.45):
    """Render overlay with different colors per object."""
    overlay = frame_rgb.copy().astype(np.float32)
    for obj_id, mask in sorted(masks_by_obj.items()):
        color = MASK_COLORS[obj_id % len(MASK_COLORS)]
        mask_bool = mask.astype(bool)
        for c in range(3):
            overlay[:, :, c] = np.where(
                mask_bool,
                overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                overlay[:, :, c],
            )
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay.astype(np.uint8), contours, -1, color, 2)

    overlay_uint8 = overlay.astype(np.uint8)
    for obj_id, mask in sorted(masks_by_obj.items()):
        color = MASK_COLORS[obj_id % len(MASK_COLORS)]
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay_uint8, contours, -1, color, 2)
    return overlay_uint8


def collect_propagation(model, session_id):
    mask_dict = {}
    for response in model.handle_stream_request(
        {"type": "propagate_in_video", "session_id": session_id}
    ):
        frame_idx = response.get("frame_index")
        if frame_idx is None:
            continue
        outputs = response.get("outputs", {})
        obj_ids = outputs.get("out_obj_ids", [])
        binary_masks = outputs.get("out_binary_masks")
        if binary_masks is None:
            mask_dict[frame_idx] = {}
            continue
        if isinstance(obj_ids, torch.Tensor):
            obj_ids = obj_ids.cpu().numpy()
        if isinstance(binary_masks, torch.Tensor):
            binary_masks = binary_masks.cpu().numpy()
        masks = {}
        for i, oid in enumerate(obj_ids):
            m = binary_masks[i]
            if m.ndim == 3:
                m = m[0]
            masks[int(oid)] = m
        mask_dict[frame_idx] = masks
    torch.cuda.synchronize()
    return mask_dict


def run_single_prompt(model, frame_dir, prompt):
    """Run detection + propagation for one text prompt in its own session."""
    response = model.handle_request(
        {"type": "start_session", "resource_path": frame_dir}
    )
    session_id = response["session_id"]

    print(f"  Adding text prompt: '{prompt}' (session {session_id[:8]}...)")
    resp = model.handle_request({
        "type": "add_prompt",
        "session_id": session_id,
        "frame_index": 0,
        "text": prompt,
    })
    out = resp.get("outputs", {})
    obj_ids = out.get("out_obj_ids", [])
    if hasattr(obj_ids, "tolist"):
        obj_ids = obj_ids.tolist()
    print(f"    detected obj_ids: {obj_ids}")

    mask_dict = collect_propagation(model, session_id)
    model.handle_request({"type": "close_session", "session_id": session_id})

    return mask_dict


def merge_mask_dicts(mask_dicts_list, img_h, img_w):
    """Merge masks from multiple sessions into per-frame combined masks.

    Each prompt's objects get a unique global ID across all prompts.
    Returns: {frame_idx: {global_obj_id: mask}}
    """
    merged = {}
    global_id = 0
    prompt_obj_map = []

    for prompt_idx, mask_dict in enumerate(mask_dicts_list):
        frame0 = mask_dict.get(0, {})
        local_ids = sorted(frame0.keys())
        id_remap = {}
        for lid in local_ids:
            id_remap[lid] = global_id
            global_id += 1
        prompt_obj_map.append(id_remap)

        for frame_idx, masks in mask_dict.items():
            if frame_idx not in merged:
                merged[frame_idx] = {}
            for lid, m in masks.items():
                gid = id_remap.get(lid)
                if gid is None:
                    continue
                merged[frame_idx][gid] = m

    return merged, prompt_obj_map


def main():
    parser = argparse.ArgumentParser(description="SAM3 Video Object Segmentation")
    parser.add_argument("--video", type=str, required=True)
    parser.add_argument("--text_prompt", type=str, nargs="+",
                        default=["hand", "robotic hand"],
                        help="One or more text prompts (each runs a separate session)")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output_dir", type=str, default="video/output")
    args = parser.parse_args()

    os.environ["USE_PERFLIB"] = "1"
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

    # Extract frames
    frame_dir = "/tmp/sam3_segment_frames"
    n_frames = extract_frames(args.video, frame_dir)

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()

    img = load_frame(frame_dir, 0)
    img_h, img_w = img.shape[:2]
    print(f"Video: {img_w}x{img_h}, {n_frames} frames, {fps:.1f} fps")

    # Build model
    from sam3 import build_sam3_predictor

    print("Building SAM3 model...")
    model = build_sam3_predictor(
        version="sam3",
        checkpoint_path=args.checkpoint,
        compile=False,
        async_loading_frames=False,
    )

    # Run each prompt in its own session
    all_mask_dicts = []
    for prompt in args.text_prompt:
        print(f"\n--- Prompt: '{prompt}' ---")
        md = run_single_prompt(model, frame_dir, prompt)
        frame0 = md.get(0, {})
        total_px = sum(int(m.astype(bool).sum()) for m in frame0.values())
        print(f"    {len(frame0)} object(s), {total_px} total pixels on frame 0")
        print(f"    Propagated through {len(md)} frames")
        all_mask_dicts.append(md)

    # Merge masks from all prompts
    merged, prompt_obj_map = merge_mask_dicts(all_mask_dicts, img_h, img_w)

    frame0_merged = merged.get(0, {})
    all_obj_ids = sorted(frame0_merged.keys())
    print(f"\n=== Merged: {len(all_obj_ids)} object(s) total ===")
    for i, prompt in enumerate(args.text_prompt):
        remap = prompt_obj_map[i]
        print(f"  '{prompt}' -> global IDs: {remap}")
    for oid in all_obj_ids:
        m = frame0_merged[oid]
        color = MASK_COLORS[oid % len(MASK_COLORS)]
        print(f"  obj {oid}: {int(m.astype(bool).sum())} pixels, color={color}")

    # Save results
    overlay_dir = os.path.join(args.output_dir, "overlays")
    mask_dir = os.path.join(args.output_dir, "masks")
    for d in [overlay_dir, mask_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    # Per-object mask directories
    per_obj_dirs = {}
    for oid in all_obj_ids:
        d = os.path.join(args.output_dir, f"mask_obj{oid}")
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)
        per_obj_dirs[oid] = d

    print(f"Saving overlay frames and masks to {args.output_dir} ...")

    for frame_idx in sorted(merged.keys()):
        masks = merged[frame_idx]
        frame_rgb = load_frame(frame_dir, frame_idx)

        overlay = render_multi_overlay(frame_rgb, masks)
        overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
        cv2.imwrite(
            os.path.join(overlay_dir, f"{frame_idx:05d}.png"), overlay_bgr
        )

        combined_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        for oid, m in masks.items():
            combined_mask = np.maximum(combined_mask, m.astype(np.uint8))
        cv2.imwrite(
            os.path.join(mask_dir, f"{frame_idx:05d}.png"), combined_mask * 255
        )

        for oid in all_obj_ids:
            m = masks.get(oid)
            if m is not None:
                cv2.imwrite(
                    os.path.join(per_obj_dirs[oid], f"{frame_idx:05d}.png"),
                    m.astype(np.uint8) * 255,
                )
            else:
                cv2.imwrite(
                    os.path.join(per_obj_dirs[oid], f"{frame_idx:05d}.png"),
                    np.zeros((img_h, img_w), dtype=np.uint8),
                )

    # Compose output video
    video_out_path = os.path.join(args.output_dir, "segmented_video.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(video_out_path, fourcc, fps, (img_w, img_h))

    for frame_idx in range(n_frames):
        overlay_path = os.path.join(overlay_dir, f"{frame_idx:05d}.png")
        if os.path.exists(overlay_path):
            frame = cv2.imread(overlay_path)
        else:
            frame = cv2.imread(os.path.join(frame_dir, f"{frame_idx:05d}.jpg"))
        writer.write(frame)

    writer.release()

    print(f"\nDone! Prompts: {args.text_prompt}")
    print(f"  Overlay frames:  {overlay_dir}/")
    print(f"  Combined masks:  {mask_dir}/")
    for oid, d in per_obj_dirs.items():
        print(f"  Obj {oid} masks:    {d}/")
    print(f"  Output video:    {video_out_path}")


if __name__ == "__main__":
    main()
