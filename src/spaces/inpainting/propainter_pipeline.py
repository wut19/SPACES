"""
Self-contained ProPainter inpainting glue (no external `sam3_propainter_pipeline`).

Wraps the vendored ``thirdparty/ProPainter/inference_propainter.py`` CLI as a
subprocess (run from the ProPainter dir so its model weights resolve), and
locates the produced ``<output>/<video_stem>/inpaint_out.mp4``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from spaces.cpu_budget import thread_budget


def _cpu_thread_budget() -> int:
    """This job's thread share; see ``spaces.cpu_budget`` for why this exists.

    Sized by ``SPACES_PROPAINTER_CONCURRENCY``, exported per job by the orchestrator
    with the ``propainter`` stage's actual concurrency limit; ``SPACES_PROPAINTER_THREADS``
    overrides it manually.
    """
    return thread_budget("SPACES_PROPAINTER_CONCURRENCY",
                         override_env="SPACES_PROPAINTER_THREADS")


def get_video_fps(video_path: str) -> float:
    """Read FPS from a video via OpenCV."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return float(fps) if fps and fps > 0 else 30.0


def _video_frame_count(video_path: str) -> int:
    """Frame count from the container header, or 0 if it cannot be read.

    Returns 0 rather than raising: this only feeds a pre-flight sanity check, and a
    header we cannot parse must not be the reason inpainting refuses to run.
    """
    try:
        import cv2
    except Exception:  # noqa: BLE001 - cv2 optional for this check
        return 0
    cap = cv2.VideoCapture(str(video_path))
    try:
        if not cap.isOpened():
            return 0
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    finally:
        cap.release()
    return max(0, n)


def run_propainter_inpainting(
    *,
    video_path: str,
    mask_dir: str,
    propainter_dir: str,
    output_dir: str,
    fps: float,
    height: int = -1,
    width: int = -1,
    resize_ratio: float = 1.0,
    mask_dilation: int = 8,
    ref_stride: int = 10,
    neighbor_length: int = 10,
    subvideo_length: int = 80,
    raft_iter: int = 32,
    use_fp16: bool = False,
    save_frames: bool = False,
    restore_full_res: bool = True,
    max_decode_frames: int = 2000,
) -> str:
    """Inpaint ``video_path`` using the masks in ``mask_dir`` via ProPainter.

    ``max_decode_frames`` bounds the clip length this will attempt: ProPainter's
    reader decodes the whole video into one in-memory tensor, which dies inside
    libswscale well below the pipeline's ``--max_episode_frames`` (that cap is sized
    for SAM3, which chunks). Measured failures sat at 2,649-3,245 frames, so the
    default leaves headroom below them; 0 disables the check.

    Returns the directory holding ``inpaint_out.mp4``
    (``<output_dir>/<video_stem>``).
    """
    propainter_dir = Path(propainter_dir).expanduser().resolve()
    script = propainter_dir / "inference_propainter.py"
    if not script.is_file():
        raise FileNotFoundError(f"ProPainter inference script not found: {script}")

    video_path = str(Path(video_path).expanduser().resolve())
    mask_dir = str(Path(mask_dir).expanduser().resolve())
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    # PRE-FLIGHT: one mask per video frame, or ProPainter dies indexing past the end.
    #
    # inference_propainter.py walks the video's frames and indexes the mask list:
    #
    #     mask_ = np.expand_dims(np.array(masks_dilated[i]), 2) ...
    #     IndexError: list index out of range
    #
    # -- a bare IndexError from inside vendored code, with nothing to say which stage
    # was actually at fault. The real cause is upstream: a mask directory left
    # half-written by an interrupted SAM3 run, which the orchestrator's resume
    # predicate accepts because SOME PNGs exist. Observed on batch3 as 75 pairs
    # holding as little as 1 mask for 409 frames, failing inpainting on every retry
    # forever while the sam3 stage reported nothing to do.
    #
    # Checking here costs one directory listing and one video header read against
    # ProPainter's minutes, and turns that into a message naming both counts and the
    # fix. Raised as an error rather than silently trimming: fewer masks means the
    # robot was never segmented in those frames, so inpainting them would leave the
    # robot in the "robot-free" background.
    _n_masks = len([p for p in Path(mask_dir).glob("*.png")])
    _n_frames = _video_frame_count(video_path)
    if _n_frames and _n_masks < _n_frames:
        raise RuntimeError(
            f"incomplete masks: {_n_masks} mask(s) in {mask_dir} for a {_n_frames}-frame "
            f"video ({100 * _n_masks / _n_frames:.0f}%). ProPainter needs one mask per "
            f"frame and would raise IndexError. The mask directory is almost certainly "
            f"a partial write from an interrupted SAM3 run -- delete it and let the "
            f"sam3 stage redo it.")

    # PRE-FLIGHT: the clip has to be decodable in one piece.
    #
    # inference_propainter.py reads the input with torchvision.io.read_video, which
    # decodes the ENTIRE clip into a single in-memory tensor. Two shapes of clip make
    # that fail inside libswscale before any model is built, with the same opaque
    # error either way:
    #
    #     av.error.BlockingIOError: [Errno 11] Resource temporarily unavailable
    #     [swscaler] Failed initializing scaling graph (Resource temporarily unavailable)
    #
    # 1. VERY LONG clips. Measured on batch4/batch5, the failures sat at the 99.7-100th
    #    percentile of episode length -- 2,649-3,245 frames against a median of ~200 --
    #    and failed at ~19s, consistently on BOTH cameras and across datasets and runs.
    #    --max_episode_frames (4000) admits them because it is sized for SAM3's VRAM,
    #    which chunks; read_video does not chunk, so it gives out earlier.
    # 2. DEGENERATE 1-frame clips, which failed at ~7s.
    #
    # Both are properties of the recording, so retrying never helps: these pairs failed
    # identically on every run. Fail here with the frame count named, so the cause is
    # visible and the cap can be set from evidence instead of from a stack trace.
    if _n_frames == 1:
        raise RuntimeError(
            f"degenerate video: {video_path} has a single frame. torchvision.io.read_video "
            f"fails initialising a scaling graph for it, so ProPainter cannot run. This is "
            f"a property of the recording -- exclude the episode rather than retrying it.")
    if _n_frames and max_decode_frames and _n_frames > max_decode_frames:
        raise RuntimeError(
            f"clip too long to decode in one piece: {video_path} has {_n_frames} frames, "
            f"over the {max_decode_frames}-frame limit. ProPainter's reader "
            f"(torchvision.io.read_video) decodes the WHOLE clip into one in-memory "
            f"tensor and dies inside libswscale ('Failed initializing scaling graph') "
            f"well below --max_episode_frames, which is sized for SAM3's chunked VRAM "
            f"use. Raise --propainter_max_decode_frames if the node has the RAM, or "
            f"lower --max_episode_frames to exclude clips like this up front.")

    cmd = [
        sys.executable,
        str(script),
        "-i", video_path,
        "-m", mask_dir,
        "-o", str(output_dir),
        "--resize_ratio", str(resize_ratio),
        "--height", str(int(height)),
        "--width", str(int(width)),
        "--mask_dilation", str(int(mask_dilation)),
        "--ref_stride", str(int(ref_stride)),
        "--neighbor_length", str(int(neighbor_length)),
        "--subvideo_length", str(int(subvideo_length)),
        "--raft_iter", str(int(raft_iter)),
        "--save_fps", str(int(round(fps))),
    ]
    if save_frames:
        cmd.append("--save_frames")
    if use_fp16:
        cmd.append("--fp16")

    # ProPainter loads its weights relative to its own directory.
    # expandable_segments reduces CUDA fragmentation so a large --subvideo_length
    # (wide reference reach; see configs/spaces.yaml) fits in VRAM.
    env = dict(os.environ)
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    # CPU thread budget -- see _cpu_thread_budget(). inference_propainter.py sets no
    # thread limits of its own, so torch, OpenMP and PyAV/libswscale each default to
    # "use every visible core". With --limit_propainter concurrent jobs per node that
    # is an oversubscription race: observed on batch4, 8 ProPainter processes started
    # simultaneously and every one of them died within ~18s with
    #   av.error.BlockingIOError: [Errno 11] Resource temporarily unavailable
    #   [swscaler] Failed initializing scaling graph (Resource temporarily unavailable)
    # -- libswscale's internal thread pool failing pthread_create because the pod's
    # aggregate thread count (8 jobs x (ffmpeg + RAFT + flow-completion + inpainting,
    # each spinning up "every core" worth of threads)) blew past the container's
    # pids.max cgroup limit at the moment they all started. Capping each job's share
    # keeps the aggregate under that limit instead of each job assuming it owns the
    # node -- the same fix already applied to rendering and extrinsic fitting.
    per = _cpu_thread_budget()
    env.update({"OMP_NUM_THREADS": str(per), "MKL_NUM_THREADS": str(per),
               "OPENBLAS_NUM_THREADS": str(per), "NUMEXPR_NUM_THREADS": str(per),
               "OPENCV_FFMPEG_THREAD_COUNT": str(per)})
    subprocess.run(cmd, check=True, cwd=str(propainter_dir), env=env)

    save_root = output_dir / Path(video_path).stem
    result = save_root / "inpaint_out.mp4"
    if not result.is_file():
        raise RuntimeError(f"ProPainter did not produce {result}")

    # When ProPainter processed at reduced resolution (resize_ratio<1 or height/width),
    # its output frame is ENTIRELY at that reduced size — the inpainted hole AND a
    # downscaled copy of the background. Upscaling the whole frame blurs the background.
    # Instead paste only the (upsampled) inpainted region into the ORIGINAL full-res
    # frame within the dilated mask, so the background stays sharp. No-op at full res.
    if restore_full_res:
        import cv2
        import numpy as np
        import imageio.v2 as imageio

        def _read_all(path):
            cap = cv2.VideoCapture(str(path)); frs = []
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frs.append(fr)
            cap.release(); return frs

        orig = _read_all(video_path)      # BGR, full res
        inp = _read_all(result)           # BGR, ProPainter's (reduced) res
        if orig and inp and inp[0].shape[:2] != orig[0].shape[:2]:
            sh, sw = orig[0].shape[:2]
            mask_files = sorted(Path(mask_dir).glob("*.png"))
            ker = (cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * int(mask_dilation) + 1, 2 * int(mask_dilation) + 1))
                if mask_dilation > 0 else None)
            n = min(len(orig), len(inp), len(mask_files))
            out = []
            for i in range(n):
                up = cv2.resize(inp[i], (sw, sh), interpolation=cv2.INTER_CUBIC)
                m = cv2.imread(str(mask_files[i]), 0)
                if m.shape[:2] != (sh, sw):
                    m = cv2.resize(m, (sw, sh), interpolation=cv2.INTER_NEAREST)
                if ker is not None:
                    m = cv2.dilate(m, ker)
                mb = (m > 127)[:, :, None]
                comp = np.where(mb, up, orig[i]).astype(np.uint8)
                out.append(cv2.cvtColor(comp, cv2.COLOR_BGR2RGB))
            imageio.mimwrite(str(result), out, fps=int(round(fps)), quality=7)
            print(f"[propainter] restored full res: pasted {inp[0].shape[1]}x{inp[0].shape[0]} "
                  f"inpaint into {sw}x{sh} original within mask (background kept sharp)")
    return str(save_root)
