"""
Segment hand and robotic hand in a video using SAM3.

Runs two separate sessions with text prompts "hand" and "robotic hand",
keeps only the largest detected object from each, then merges the masks.

Outputs:
  <output_dir>/
    overlays/          - per-frame overlay visualizations
    masks/             - per-frame combined binary masks
    mask_hand/         - per-frame binary masks for the hand
    mask_robotic_hand/ - per-frame binary masks for the robotic hand
    segmented_video.mp4

Usage:
  conda run -n sam3 python scripts/sam3_segment.py \\
    --video video/rightImg.mp4 \\
    --checkpoint /path/to/sam3.pt \\
    --output_dir video/output
"""

import argparse
import os
import shutil

import cv2
import numpy as np
import torch

HAND_COLOR = (0, 255, 0)          # green
ROBOTIC_HAND_COLOR = (0, 150, 255) # blue

PROMPTS = {
    "hand": HAND_COLOR,
    "robotic hand": ROBOTIC_HAND_COLOR,
}


# ---------------------------------------------------------------------------
# Frame I/O
# ---------------------------------------------------------------------------

def extract_frames(video_path, output_dir):
    """Extract video frames to JPEG files. Reuses existing frames if present."""
    if os.path.exists(output_dir) and len(os.listdir(output_dir)) > 0:
        n = len([f for f in os.listdir(output_dir) if f.endswith(".jpg")])
        print(f"  Reusing {n} cached frames in {output_dir}")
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
    print(f"  Extracted {idx} frames to {output_dir}")
    return idx


def load_frame_rgb(frame_dir, frame_idx):
    path = os.path.join(frame_dir, f"{frame_idx:05d}.jpg")
    return cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)


def get_video_fps(video_path):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return fps


# ---------------------------------------------------------------------------
# SAM3 helpers
# ---------------------------------------------------------------------------

def propagate_masks(model, session_id):
    """Run propagation and collect per-frame masks.

    Returns {frame_idx: {obj_id: np.ndarray(H, W)}}
    """
    result = {}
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
            result[frame_idx] = {}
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
        result[frame_idx] = masks
    torch.cuda.synchronize()
    return result


def detect_and_propagate(model, frame_dir, text_prompt):
    """Detect objects with *text_prompt* on frame 0 and propagate.

    All detected objects are kept and merged into a single binary mask per frame.
    Returns {frame_idx: np.ndarray(H, W)}.
    """
    resp = model.handle_request(
        {"type": "start_session", "resource_path": frame_dir}
    )
    session_id = resp["session_id"]

    resp = model.handle_request({
        "type": "add_prompt",
        "session_id": session_id,
        "frame_index": 0,
        "text": text_prompt,
    })
    out = resp.get("outputs", {})
    obj_ids = out.get("out_obj_ids", [])
    if hasattr(obj_ids, "tolist"):
        obj_ids = obj_ids.tolist()
    print(f"  '{text_prompt}': detected {len(obj_ids)} object(s)")

    mask_dict = propagate_masks(model, session_id)
    model.handle_request({"type": "close_session", "session_id": session_id})

    if not obj_ids:
        return {}

    frame0 = mask_dict.get(0, {})
    for oid in sorted(frame0.keys()):
        px = int(frame0[oid].astype(bool).sum())
        print(f"    obj {oid}: {px} pixels")

    merged = {}
    for fidx, masks in mask_dict.items():
        combined = None
        for m in masks.values():
            if combined is None:
                combined = m.astype(np.uint8)
            else:
                combined = np.maximum(combined, m.astype(np.uint8))
        if combined is not None:
            merged[fidx] = combined
    return merged


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_overlay(frame_rgb, mask_hand, mask_robotic, alpha=0.45):
    overlay = frame_rgb.copy().astype(np.float32)

    for mask, color in [(mask_hand, HAND_COLOR), (mask_robotic, ROBOTIC_HAND_COLOR)]:
        if mask is None:
            continue
        mb = mask.astype(bool)
        for c in range(3):
            overlay[:, :, c] = np.where(
                mb,
                overlay[:, :, c] * (1 - alpha) + color[c] * alpha,
                overlay[:, :, c],
            )

    out = overlay.astype(np.uint8)
    for mask, color in [(mask_hand, HAND_COLOR), (mask_robotic, ROBOTIC_HAND_COLOR)]:
        if mask is None:
            continue
        contours, _ = cv2.findContours(
            mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(out, contours, -1, color, 2)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Segment hand + robotic hand in a video with SAM3",
    )
    parser.add_argument("--video", type=str, required=True,
                        help="Path to input video")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to sam3.pt checkpoint")
    parser.add_argument("--output_dir", type=str, default="video/output",
                        help="Directory for all outputs")
    parser.add_argument("--frame_cache", type=str,
                        default="/tmp/sam3_segment_frames",
                        help="Temp directory for extracted frames")
    args = parser.parse_args()

    os.environ["USE_PERFLIB"] = "1"
    torch.autocast(device_type="cuda", dtype=torch.bfloat16).__enter__()

    # ---- Prepare frames ----
    print("[1/4] Extracting frames ...")
    n_frames = extract_frames(args.video, args.frame_cache)
    fps = get_video_fps(args.video)
    img = load_frame_rgb(args.frame_cache, 0)
    img_h, img_w = img.shape[:2]
    print(f"  Video: {img_w}x{img_h}, {n_frames} frames, {fps:.1f} fps")

    # ---- Build model ----
    print("[2/4] Loading SAM3 model ...")
    from sam3 import build_sam3_predictor
    model = build_sam3_predictor(
        version="sam3",
        checkpoint_path=args.checkpoint,
        compile=False,
        async_loading_frames=False,
    )

    # ---- Detect & propagate each prompt in its own session ----
    print("[3/4] Detecting and propagating ...")
    hand_masks = detect_and_propagate(model, args.frame_cache, "hand")
    robotic_masks = detect_and_propagate(model, args.frame_cache, "robotic hand")

    if not hand_masks and not robotic_masks:
        print("ERROR: No objects detected for either prompt!")
        return

    # ---- Save results ----
    print("[4/4] Saving results ...")
    overlay_dir = os.path.join(args.output_dir, "overlays")
    combined_dir = os.path.join(args.output_dir, "masks")
    hand_dir = os.path.join(args.output_dir, "mask_hand")
    robotic_dir = os.path.join(args.output_dir, "mask_robotic_hand")

    for d in [overlay_dir, combined_dir, hand_dir, robotic_dir]:
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d)

    all_frame_idxs = sorted(set(hand_masks.keys()) | set(robotic_masks.keys()))
    zeros = np.zeros((img_h, img_w), dtype=np.uint8)

    for fidx in all_frame_idxs:
        frame_rgb = load_frame_rgb(args.frame_cache, fidx)
        mh = hand_masks.get(fidx)
        mr = robotic_masks.get(fidx)

        # Overlay
        overlay = render_overlay(frame_rgb, mh, mr)
        cv2.imwrite(
            os.path.join(overlay_dir, f"{fidx:05d}.png"),
            cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR),
        )

        # Combined binary mask
        combined = zeros.copy()
        if mh is not None:
            combined = np.maximum(combined, mh.astype(np.uint8))
        if mr is not None:
            combined = np.maximum(combined, mr.astype(np.uint8))
        cv2.imwrite(
            os.path.join(combined_dir, f"{fidx:05d}.png"), combined * 255
        )

        # Per-object masks
        cv2.imwrite(
            os.path.join(hand_dir, f"{fidx:05d}.png"),
            (mh.astype(np.uint8) * 255) if mh is not None else zeros,
        )
        cv2.imwrite(
            os.path.join(robotic_dir, f"{fidx:05d}.png"),
            (mr.astype(np.uint8) * 255) if mr is not None else zeros,
        )

    # Output video
    video_out = os.path.join(args.output_dir, "segmented_video.mp4")
    writer = cv2.VideoWriter(
        video_out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (img_w, img_h),
    )
    for fidx in range(n_frames):
        overlay_path = os.path.join(overlay_dir, f"{fidx:05d}.png")
        if os.path.exists(overlay_path):
            frame = cv2.imread(overlay_path)
        else:
            frame = cv2.imread(
                os.path.join(args.frame_cache, f"{fidx:05d}.jpg")
            )
        writer.write(frame)
    writer.release()

    # Summary
    n_hand = sum(1 for m in hand_masks.values() if m.astype(bool).any())
    n_robotic = sum(1 for m in robotic_masks.values() if m.astype(bool).any())
    print(f"\nDone!")
    print(f"  hand:          {n_hand}/{n_frames} frames with mask (green)")
    print(f"  robotic hand:  {n_robotic}/{n_frames} frames with mask (blue)")
    print(f"  Overlays:      {overlay_dir}/")
    print(f"  Combined mask: {combined_dir}/")
    print(f"  Hand mask:     {hand_dir}/")
    print(f"  Robotic mask:  {robotic_dir}/")
    print(f"  Video:         {video_out}")


if __name__ == "__main__":
    main()
