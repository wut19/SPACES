"""
Fused, **persistent** SAM3 + ProPainter worker (opt-in, used by
``spaces.pipeline.stream --persistent_workers``).

A single long-lived process that loads **both** heavy models once — the 3.3 GB
SAM3 checkpoint and ProPainter's RAFT/flow/inpaint models — and then, per job:

  1. segments the video with the resident SAM3 (writing mask PNGs to disk for
     idempotency + inspection), then
  2. inpaints the video with the resident :class:`ProPainterEngine`, feeding it
     the masks **in memory** (no PNG re-read, no ProPainter reload, no separate
     subprocess) and writing ``<stem>/inpaint_out.mp4``.

This amortises both model loads (#1) and fuses the mask→inpaint hand-off (#4).
Jobs arrive as one JSON line per stdin; the result rc is written to a per-job
``<done>`` file so torch's C-level stdout can't corrupt the protocol.
``{"cmd": "shutdown"}`` exits.

⚠️  GPU path: needs the full SPACES runtime (SAM3 + ProPainter + CUDA). The
orchestration/protocol is covered by the CPU test-suite via a stub; the model
inference must be validated in the SPACES env.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROPAINTER_DIR = str(REPO_ROOT / "thirdparty" / "ProPainter")

# Reduce CUDA fragmentation so the larger ProPainter reference window fits VRAM.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _read_frames_pil(video_path: str):
    """Decode a video to a list of PIL RGB frames + fps (single decode)."""
    import cv2
    from PIL import Image

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        frames.append(Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))
    cap.release()
    if not frames:
        raise RuntimeError(f"No frames decoded from {video_path}")
    return frames, (float(fps) if fps and fps > 0 else 30.0)


def _serve(args: argparse.Namespace) -> int:
    # Import the native stack in a FIXED order, torch/torchvision FIRST.
    # This process loads several libraries with their own native extensions
    # (torch, torchvision, OpenCV, SAM3, ProPainter/basicsr). Letting torchvision
    # be pulled in *lazily* from deep inside SAM3's import has been observed to
    # blow up in triton's JIT decorator with a bogus
    # "TypeError: 'tuple' object is not callable" raised from inside CPython's
    # tokenize — a load-order symptom, nothing to do with the job. Importing it up
    # front is free and makes the order deterministic. It is wrapped because
    # torchvision is not strictly required by every code path here.
    import torch
    with contextlib.suppress(Exception):
        import torchvision            # noqa: F401  (import for its side effects)
    import cv2
    import imageio.v2 as imageio
    import numpy as np

    from spaces.masking.obtain_mask import _load_pipeline, run_one
    from spaces.inpainting.propainter_engine import ProPainterEngine

    build_sam3_model, _, _ = _load_pipeline()
    sam3 = build_sam3_model(args.sam3_checkpoint, compile_model=getattr(args, "sam3_compile", False))
    engine = ProPainterEngine(args.propainter_dir, use_half=args.fp16)

    try:
        while True:
            raw = sys.stdin.readline()
            if not raw:
                break
            raw = raw.strip()
            if not raw:
                continue
            try:
                job = json.loads(raw)
            except Exception:
                continue
            if job.get("cmd") == "shutdown":
                break
            done = job.get("done")
            log_path = job.get("log") or os.devnull
            rc = 0
            try:
                with open(log_path, "a") as logf, \
                        contextlib.redirect_stdout(logf), contextlib.redirect_stderr(logf):
                    video = Path(job["video"]).expanduser().resolve()
                    # 1) SAM3 masks (resident model), written to disk for idempotency.
                    # SAM3 runs under bf16 autocast (its native precision); ProPainter
                    # below runs OUTSIDE it (nesting bf16+fp16 crashes autocast).
                    mask_out = Path(job["mask_output_dir"]).expanduser().resolve()
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        mask_dir, _, fps = run_one(
                            source_path=video, output_dir=mask_out,
                            checkpoint=args.sam3_checkpoint,
                            prompts=job.get("prompts") or ["robotic arm"],
                            prompt_frame=job.get("prompt_frame"),
                            prompt_every_n=job.get("prompt_every_n"),
                            frame_cache=job.get("frame_cache"),
                            model=sam3, max_mask_gap=job.get("max_mask_gap", 2),
                            det_thresh=job.get("sam3_det_thresh", 0.6),
                            keep_top_k=job.get("sam3_keep_top_k", 0),
                            n_prompt_frames=job.get("sam3_prompt_frames", 3),
                            temporal_stride=job.get("sam3_temporal_stride", 1),
                        )
                    # 2) ProPainter inpaint (resident engine), masks in memory.
                    if job.get("inpaint", True):
                        mask_files = sorted(Path(mask_dir).glob("*.png"))
                        masks = [cv2.imread(str(p), cv2.IMREAD_GRAYSCALE) for p in mask_files]
                        if not masks:
                            raise RuntimeError(f"no masks produced for {video}")
                        frames, vfps = _read_frames_pil(str(video))
                        n = min(len(frames), len(masks))
                        # ProPainter manages its own fp16 internally; keep it OUT of any
                        # bf16 autocast (nesting bf16+fp16 -> "Unexpected floating ScalarType").
                        with torch.autocast(device_type="cuda", enabled=False):
                            comp, _ = engine.inpaint(
                                frames[:n], masks[:n],
                                height=job.get("height", -1), width=job.get("width", -1),
                                resize_ratio=job.get("resize_ratio", 1.0),
                                mask_dilation=job.get("mask_dilation", 8),
                                ref_stride=job.get("ref_stride", 10),
                                neighbor_length=job.get("neighbor_length", 10),
                                subvideo_length=job.get("subvideo_length", 80),
                                raft_iter=job.get("raft_iter", 32),
                            )
                        stem = video.stem
                        out_root = Path(job["inpaint_output_dir"]).expanduser().resolve() / stem
                        out_root.mkdir(parents=True, exist_ok=True)
                        # ProPainter processed at resize_ratio<1 returns the WHOLE frame at
                        # reduced res (inpainted hole + downscaled original background), so naively
                        # upsampling all of it blurs the background. Instead paste ONLY the
                        # inpainted region (upsampled) into the ORIGINAL full-res frame within the
                        # dilated mask, so the background stays sharp and only the small hole is soft.
                        if comp:
                            src_w, src_h = frames[0].size
                            if (comp[0].shape[1], comp[0].shape[0]) != (src_w, src_h):
                                md = int(job.get("mask_dilation", 8))
                                ker = (cv2.getStructuringElement(
                                    cv2.MORPH_ELLIPSE, (2 * md + 1, 2 * md + 1)) if md > 0 else None)
                                restored = []
                                for i, c in enumerate(comp):
                                    up = cv2.resize(c, (src_w, src_h), interpolation=cv2.INTER_CUBIC)
                                    orig = np.asarray(frames[i])[..., :3]
                                    m = masks[i]
                                    if ker is not None:
                                        m = cv2.dilate(m, ker)
                                    mb = (m > 127)[:, :, None]
                                    restored.append(np.where(mb, up, orig).astype(np.uint8))
                                comp = restored
                        save_fps = int(round(job.get("save_fps") or vfps))
                        imageio.mimwrite(str(out_root / "inpaint_out.mp4"), comp,
                                         fps=save_fps, quality=7)
            except Exception as exc:
                rc = 1
                with contextlib.suppress(Exception):
                    with open(log_path, "a") as logf:
                        logf.write(f"[fused-serve] job {job.get('tag')} failed: {exc}\n")
            if done:
                Path(done).write_text(json.dumps({"rc": rc}))
    finally:
        del sam3, engine
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description="Fused persistent SAM3+ProPainter worker (--serve).")
    p.add_argument("--serve", action="store_true", required=True)
    p.add_argument("--sam3_checkpoint", required=True)
    p.add_argument("--propainter_dir", default=DEFAULT_PROPAINTER_DIR)
    p.add_argument("--fp16", action="store_true")
    p.add_argument("--sam3_compile", action="store_true",
                   help="torch.compile the SAM3 backbone (~1.24x steady-state, ~350 s one-time "
                        "warmup — amortized here since this worker stays resident).")
    args = p.parse_args()
    return _serve(args)


if __name__ == "__main__":
    raise SystemExit(main())
