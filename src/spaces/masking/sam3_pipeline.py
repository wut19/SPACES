"""
Self-contained SAM3 video-segmentation glue (no external `sam3_propainter_pipeline`).

Text-prompted video object segmentation using the vendored ``thirdparty/sam3``
predictor API (``build_sam3_predictor`` + ``start_session`` / ``add_prompt`` /
``propagate_in_video``), adapted from ``thirdparty/sam3/scripts/segment_video.py``.

Produces a per-frame binary mask directory ``<output_dir>/masks/00000.png …``
(union of all prompts/objects), with optional short-gap filling.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import cv2
import numpy as np
import torch


def _ensure_libcuda_linkable() -> None:
    """torch.compile/Triton compiles a small launcher that links ``-lcuda``. Some
    GPU images ship only the runtime ``libcuda.so.1`` (no ``libcuda.so`` dev
    symlink), so that link step fails and the compiled backbone crashes on first
    use. If a CUDA ``stubs/libcuda.so`` is present, prepend its dir to
    ``LIBRARY_PATH`` so the launcher links against the stub (best-effort; a no-op
    if a real ``libcuda.so`` is already linkable or no stub is found)."""
    import glob
    import os
    stubs = (glob.glob("/usr/local/cuda*/targets/*/lib/stubs/libcuda.so")
             + glob.glob("/usr/local/cuda*/lib64/stubs/libcuda.so"))
    real = glob.glob("/usr/lib/x86_64-linux-gnu/libcuda.so") + glob.glob("/usr/lib/libcuda.so")
    if real or not stubs:
        return
    parts = [p for p in os.environ.get("LIBRARY_PATH", "").split(":") if p]
    for d in {os.path.dirname(p) for p in stubs}:
        if d not in parts:
            parts.insert(0, d)
    os.environ["LIBRARY_PATH"] = ":".join(parts)


def build_sam3_model(checkpoint: str, compile_model: bool = False):
    """Build the SAM3 video predictor from a checkpoint.

    ``compile_model`` enables ``torch.compile`` on the backbone/encoder. Measured
    ~1.24x steady-state on an RTX 4090 (more on GPUs with larger shared memory),
    but at a large **one-time** warmup (~350 s of compile + Triton autotune), so it
    only pays off when the model stays **resident** across many videos (a persistent
    worker / dataset-mode run) — never for a single/short clip. Requires a linkable
    ``libcuda.so`` (Triton's ``-lcuda`` step); if missing, add the CUDA
    ``targets/<arch>/lib/stubs`` dir to ``LIBRARY_PATH``."""
    from sam3 import build_sam3_predictor

    if compile_model:
        _ensure_libcuda_linkable()
    return build_sam3_predictor(
        version="sam3",
        checkpoint_path=str(checkpoint),
        compile=bool(compile_model),
        async_loading_frames=False,
    )


def _extract_frames(video_path: str, frame_dir: Path) -> tuple[int, float]:
    """Extract video frames to ``frame_dir`` as 00000.jpg …; return (count, fps)."""
    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    existing = sorted(frame_dir.glob("*.jpg")) if frame_dir.is_dir() else []
    if existing and n_src > 0 and len(existing) == n_src:
        cap.release()
        return len(existing), float(fps) if fps and fps > 0 else 30.0

    frame_dir.mkdir(parents=True, exist_ok=True)
    for p in frame_dir.glob("*.jpg"):
        p.unlink()
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.imwrite(str(frame_dir / f"{idx:05d}.jpg"), frame)
        idx += 1
    cap.release()
    return idx, float(fps) if fps and fps > 0 else 30.0


def _prompt_frames(prompt_frame: int | None, prompt_every_n: int | None, n_frames: int,
                   n_prompt_frames: int = 3) -> list[int]:
    """Frames at which to (re-)detect the prompt. Explicit ``prompt_frame`` /
    ``prompt_every_n`` win; otherwise default to ``n_prompt_frames`` evenly-
    spaced frames across the clip (including both ends), so the arm is
    re-anchored at several poses instead of a single mid-clip detection."""
    frames: set[int] = set()
    if prompt_frame is not None:
        frames.add(max(0, min(int(prompt_frame), n_frames - 1)))
    if prompt_every_n and int(prompt_every_n) > 0:
        frames.update(range(0, n_frames, int(prompt_every_n)))
    if not frames:
        k = max(1, int(n_prompt_frames))
        if k <= 1 or n_frames <= 1:
            frames.add(n_frames // 2)
        else:
            frames.update(int(round(x)) for x in np.linspace(0, n_frames - 1, k))
    return sorted(frames)


def _collect_propagation(model, session_id, keep_top_k: int = 0) -> dict[int, np.ndarray | None]:
    """Run propagation; return {frame_index: union binary mask (bool) or None}.

    SAM3 tracks one or more objects matching the prompt; we **merge** (union)
    them per frame so multi-part detections (e.g. arm links + gripper) all end
    up in the mask. When ``keep_top_k > 0`` only the ``keep_top_k`` highest-
    scoring objects (by ``out_probs``) are merged — a safety cap against
    spurious low-confidence detections once the detection gate is loosened.
    ``keep_top_k == 0`` (default) merges every tracked object."""
    out: dict[int, np.ndarray | None] = {}
    for response in model.handle_stream_request(
        {"type": "propagate_in_video", "session_id": session_id}
    ):
        fi = response.get("frame_index")
        if fi is None:
            continue
        outputs = response.get("outputs", {})
        masks = outputs.get("out_binary_masks")
        if masks is None:
            out[fi] = None
            continue
        if isinstance(masks, torch.Tensor):
            masks = masks.cpu().numpy()
        probs = outputs.get("out_probs")
        if isinstance(probs, torch.Tensor):
            probs = probs.cpu().numpy()
        order = range(len(masks))
        if keep_top_k and probs is not None and len(probs) == len(masks) and len(masks) > keep_top_k:
            order = list(np.argsort(np.asarray(probs).ravel())[::-1][:keep_top_k])
        union = None
        for i in order:
            mi = masks[i]
            if mi.ndim == 3:
                mi = mi[0]
            mi = mi.astype(bool)
            union = mi if union is None else (union | mi)
        out[fi] = union
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return out


def _set_det_thresholds(model, det_thresh: float) -> dict:
    """Lower SAM3's detection gate in-process so more instances of the prompt
    survive. Returns the previous values for restoration. Base SAM3 stores
    ``new_det_thresh`` (0.7) and ``score_threshold_detection`` (0.5) on the
    inner model; ``det_nms_thresh`` is intentionally left untouched (raising it
    suppresses the confident gripper). A no-op if the attributes are absent."""
    inner = getattr(model, "model", None)
    old: dict = {}
    if inner is not None:
        for attr in ("new_det_thresh", "score_threshold_detection"):
            if hasattr(inner, attr):
                old[attr] = getattr(inner, attr)
                setattr(inner, attr, float(det_thresh))
    return old


def _restore_det_thresholds(model, old: dict) -> None:
    inner = getattr(model, "model", None)
    if inner is not None:
        for attr, val in old.items():
            setattr(inner, attr, val)


def _merge_into(combined: dict[int, np.ndarray | None], per_frame: dict[int, np.ndarray | None]) -> None:
    """Union ``per_frame`` masks into ``combined`` in place."""
    for fi, m in per_frame.items():
        if m is None:
            continue
        m = m.astype(bool)
        combined[fi] = m if combined.get(fi) is None else (combined[fi] | m)


def _segment_one_prompt(model, frame_dir: Path, prompt: str, prompt_frames: list[int],
                        keep_top_k: int = 0):
    resp = model.handle_request({"type": "start_session", "resource_path": str(frame_dir)})
    sid = resp["session_id"]
    for fi in prompt_frames:
        model.handle_request(
            {"type": "add_prompt", "session_id": sid, "frame_index": int(fi), "text": prompt}
        )
    masks = _collect_propagation(model, sid, keep_top_k=keep_top_k)
    model.handle_request({"type": "close_session", "session_id": sid})
    return masks


def _fill_gaps(per_frame: dict[int, np.ndarray | None], n_frames: int, max_gap: int):
    """Fill empty mask spans (<= max_gap frames) bounded by non-empty masks by
    carrying the previous frame's mask forward."""
    if max_gap <= 0:
        return per_frame

    def nonempty(i: int) -> bool:
        m = per_frame.get(i)
        return m is not None and bool(m.any())

    i = 0
    while i < n_frames:
        if nonempty(i):
            i += 1
            continue
        j = i
        while j < n_frames and not nonempty(j):
            j += 1
        left_ok = i - 1 >= 0 and nonempty(i - 1)
        right_ok = j < n_frames and nonempty(j)
        if left_ok and right_ok and (j - i) <= max_gap:
            fill = per_frame[i - 1]
            for k in range(i, j):
                per_frame[k] = fill.copy()
        i = j
    return per_frame


def run_sam3_segmentation_with_model(
    model,
    *,
    video_path: str,
    prompts: list[str],
    output_dir: str,
    frame_cache: str | None = None,
    prompt_frame: int | None = None,
    prompt_every_n: int | None = None,
    max_mask_gap: int = 2,
    det_thresh: float = 0.6,
    keep_top_k: int = 0,
    n_prompt_frames: int = 3,
    seg_downscale: float = 1.0,
    temporal_stride: int = 1,
) -> tuple[str, int, float]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = output_dir / "masks"

    frame_dir = (
        Path(frame_cache)
        if frame_cache
        else Path("/tmp") / f"sam3_frames_{Path(video_path).stem}"
    )
    n_frames, fps = _extract_frames(video_path, frame_dir)
    if n_frames == 0:
        raise RuntimeError(f"No frames extracted from {video_path}")

    pframes = _prompt_frames(prompt_frame, prompt_every_n, n_frames, n_prompt_frames)
    img0 = cv2.imread(str(frame_dir / "00000.jpg"))
    h, w = img0.shape[:2]

    # Half-res segmentation: SAM3 inference cost is ~proportional to pixels, and
    # arm silhouettes survive downscaling, so optionally segment on downscaled
    # frames and upsample the masks back to full res (masks on disk stay full res,
    # so inpainting / extrinsic fitting are unaffected).
    seg_frame_dir = frame_dir
    if 0.0 < float(seg_downscale) < 1.0:
        dw = max(8, int(round(w * seg_downscale)))
        dh = max(8, int(round(h * seg_downscale)))
        seg_frame_dir = frame_dir.parent / f"{frame_dir.name}_seg{dw}x{dh}"
        seg_frame_dir.mkdir(parents=True, exist_ok=True)
        for jpg in sorted(frame_dir.glob("*.jpg")):
            im = cv2.imread(str(jpg))
            cv2.imwrite(str(seg_frame_dir / jpg.name),
                        cv2.resize(im, (dw, dh), interpolation=cv2.INTER_AREA))
        print(f"[sam3] segmenting at {dw}x{dh} (downscale {seg_downscale}); "
              f"masks upsampled to {w}x{h}", flush=True)

    # Multi-frame prompting: re-detect the prompt at several frames across the
    # clip and **merge** all detections. A single mid-clip detection anchors the
    # tracker to one pose, so as the arm moves far from it parts get dropped
    # (and occasional per-frame tracking glitches leave a frame near-empty);
    # re-anchoring at several poses fixes both. SAM3's *text* ``add_prompt``
    # resets the session state, so each prompt frame runs in its **own** session
    # (``_segment_one_prompt`` with a single-frame list) and the per-frame unions
    # are combined here. ``det_thresh`` loosens the detection gate for the whole
    # run so low-confidence arm parts survive (<=0 keeps SAM3's built-in gate).
    # Temporal downsampling: segment only every ``temporal_stride``-th frame (SAM3
    # tracks the subset as a short video with the k prompts spread over IT), then
    # upsample the masks back to all frames by nearest-copy. At ~30 fps the arm
    # moves little over a couple of frames, so a copied mask (grown by the inpaint
    # dilation) still covers it; this cuts SAM3 cost ~stride x while KEEPING the
    # multi-prompt (k) robustness — measured ~0.91 mask IoU + ~97% arm coverage at
    # stride 3 vs full k=3.
    stride = max(1, int(temporal_stride))
    if stride > 1 and n_frames > stride:
        sub_idx = list(range(0, n_frames, stride))
        seg_dir = seg_frame_dir.parent / f"{seg_frame_dir.name}_ts{stride}"
        if seg_dir.exists():
            shutil.rmtree(seg_dir)
        seg_dir.mkdir(parents=True, exist_ok=True)
        for j, oi in enumerate(sub_idx):
            shutil.copy(seg_frame_dir / f"{oi:05d}.jpg", seg_dir / f"{j:05d}.jpg")
        n_seg = len(sub_idx)
        pframes_seg = _prompt_frames(None, None, n_seg, n_prompt_frames)
        print(f"[sam3] temporal stride {stride}: segmenting {n_seg}/{n_frames} frames "
              f"(prompts {pframes_seg}); masks nearest-upsampled to all {n_frames}", flush=True)
    else:
        seg_dir, n_seg, pframes_seg = seg_frame_dir, n_frames, pframes

    old = _set_det_thresholds(model, det_thresh) if (det_thresh and det_thresh > 0) else {}
    try:
        seg_masks: dict[int, np.ndarray | None] = {i: None for i in range(n_seg)}
        for prompt in prompts:
            for pf in pframes_seg:
                _merge_into(seg_masks, _segment_one_prompt(model, seg_dir, prompt, [pf],
                                                           keep_top_k=keep_top_k))
    finally:
        _restore_det_thresholds(model, old)

    seg_masks = _fill_gaps(seg_masks, n_seg, max_mask_gap)
    if stride > 1 and n_frames > stride:
        combined = {i: seg_masks.get(min(int(round(i / stride)), n_seg - 1))
                    for i in range(n_frames)}
    else:
        combined = seg_masks

    if mask_dir.exists():
        shutil.rmtree(mask_dir)
    mask_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_frames):
        m = combined.get(i)
        if m is None:
            out = np.zeros((h, w), np.uint8)
        else:
            out = m.astype(np.uint8) * 255
            if out.shape[:2] != (h, w):        # upsample half-res masks back to full res
                out = cv2.resize(out, (w, h), interpolation=cv2.INTER_NEAREST)
        cv2.imwrite(str(mask_dir / f"{i:05d}.png"), out)

    return str(mask_dir), n_frames, float(fps)


def run_sam3_segmentation(
    *,
    video_path: str,
    checkpoint: str,
    prompts: list[str],
    output_dir: str,
    frame_cache: str | None = None,
    prompt_frame: int | None = None,
    prompt_every_n: int | None = None,
    max_mask_gap: int = 2,
    det_thresh: float = 0.6,
    keep_top_k: int = 0,
    n_prompt_frames: int = 3,
    seg_downscale: float = 1.0,
    temporal_stride: int = 1,
    compile_model: bool = False,
) -> tuple[str, int, float]:
    model = build_sam3_model(checkpoint, compile_model=compile_model)
    try:
        return run_sam3_segmentation_with_model(
            model,
            video_path=video_path,
            prompts=prompts,
            output_dir=output_dir,
            frame_cache=frame_cache,
            prompt_frame=prompt_frame,
            prompt_every_n=prompt_every_n,
            max_mask_gap=max_mask_gap,
            det_thresh=det_thresh,
            keep_top_k=keep_top_k,
            n_prompt_frames=n_prompt_frames,
            seg_downscale=seg_downscale,
            temporal_stride=temporal_stride,
        )
    finally:
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
