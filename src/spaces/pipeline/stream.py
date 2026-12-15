"""
End-to-end **prep + execution pipeline** for SPACES.

The DAG is::

    droid2cei -> sam3 -> propainter ┐
                        fit_cei     ├-> render -> composite
              align ────────────────┘

``--order`` picks how that DAG is walked. All three orders produce identical
outputs and every stage is idempotent, so a run resumes wherever the last one
stopped regardless of which order was used.

* ``--order stage`` — **STAGE-MAJOR, the default.** Each stage runs to
  completion over the WHOLE dataset before the next one starts::

      1. droid2cei   all episodes
      2. sam3        all (episode, camera)
      3. propainter  all (episode, camera)
      4. align       all episodes
      5. extrinsic   seed, then all (episode, camera)
      6. render      all (episode, camera)  ->  finalize

  Within a phase every item is dispatched at once and gated only by that stage's
  semaphore, so a phase is as parallel as its ``--limit_*`` allows. This is the
  easiest order to supervise — you can inspect every mask before paying for
  inpainting, and every warm-start GUI pick lands in one sitting — but stages
  cannot overlap, so the GPU idles through CPU-bound phases and total wall time
  is usually longer than ``stream``. ``align`` is sequenced between propainter
  and extrinsic because the renderer cannot run without it.

* ``--order stream`` — per-episode chains: ``(sam3 -> propainter) ‖ align ->
  extrinsic -> render`` for each episode, all stages overlapping across
  episodes. Keeps every stage (and every GPU) busy; fastest end-to-end.

* ``--order wave`` — two waves: every episode's prepare (masks + inpaint + align
  + extrinsic), then every render.

The **prep phase** (dataset-level, run once) always converts first:
``droid2cei`` per episode, in parallel. It then bootstraps the per-camera **seed
extrinsic** through the streaming reuse-aware capability (``fit_cei --stream`` on
a seed episode, establishing ``<cam>_ext_param/{extrinsic.json, pool/,
extrinsic_map.json}``) — the pipeline never assumes the extrinsic is
pre-estimated. ``--no_ensure_extrinsics`` falls back to a single blind
``fit_cei`` (classic fixed-rig). In stage-major order that seeding moves into
phase 5, so nothing extrinsic-related runs before it — and because every
episode already has masks by then, seeding needs no extra ``sam3`` pass.

Optimisation knobs:

* ``--persistent_workers`` keeps SAM3 + ProPainter resident in one long-lived
  *fused* worker (``spaces.pipeline.fused_worker``): it segments then inpaints in a
  single process with the masks passed in memory, so the 3.3 GB SAM3 checkpoint
  and ProPainter's weights load once instead of per (episode, camera), and the
  mask->inpaint PNG round-trip is skipped. Models stay serialised (single GPU).
  RoboGS render is unaffected (it runs as its own nested subprocess).
  Note that under ``--order stage`` the mask->inpaint *fusion* cannot apply (a
  dataset-wide barrier separates the two stages); SAM3 still loads once for the
  whole sam3 phase, and propainter runs as its own subprocess per job.
* ``--limit_*`` raise per-stage concurrency to fill spare VRAM.

Adaptive scaling (single GPU / many GPUs / many nodes):

* **GPUs.** The orchestrator auto-detects the visible GPUs (from
  ``CUDA_VISIBLE_DEVICES``, else ``nvidia-smi``; override with ``--gpus``) and
  a :class:`~spaces.pipeline.scheduling.GpuScheduler` pins every GPU-bound stage
  subprocess to one device via ``CUDA_VISIBLE_DEVICES`` (least-loaded first).
  The per-stage limits default to the pool capacity
  (``len(gpus) * --jobs_per_gpu``), so one GPU behaves exactly as before while N
  GPUs are filled with no manual tuning.
* **Nodes.** ``--num_nodes`` / ``--node_rank`` (auto-detected from Slurm /
  OpenMPI / ``SPACES_*`` env vars) split the episode list into disjoint strided
  shards over a shared filesystem. Each node runs this same idempotent
  orchestrator over its own shard; the primary node (rank 0) fits the one shared
  per-camera extrinsic while the others wait on a filesystem barrier.

The orchestrator is a single asyncio process that spawns each stage as a
subprocess. All stages run in the unified ``SPACES`` conda env (created by
``scripts/create_spaces_env.sh``) — activate the env and no interpreter override
is needed.

Concurrency defaults for a single ~24 GB GPU + 8-16 CPU cores:

* ``sam3``      = 1 (~4 GB VRAM)          } SAM3 + ProPainter share the GPU;
* ``propainter``= 1 (~6 GB VRAM)          } together ~10-12 GB peak
* ``render``    = 1 (~4 GB VRAM)
* ``droid2cei`` / ``fit_cei`` / ``align`` = 1 (dataset-wide, run once during prep)

Run::

    conda activate SPACES
    python -m spaces.pipeline.stream --input_dir data/droid --target franka_leap \
        --cameras ext1 ext2

Add ``--dry_run`` to just print the DAG state without running anything.
Skips finished stages automatically by checking for their artifact files, so
re-running is idempotent.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Iterable, Optional

from spaces import layout
from spaces.config import apply_config, parse_camera_overrides
from spaces.pipeline import scheduling
from spaces.pipeline.scheduling import GpuScheduler, NodeContext, rank_exit_barrier

_REPO_ROOT = Path(__file__).resolve().parents[3]


# ────────────────────────────────────────────────────────────────────
# Config
# ────────────────────────────────────────────────────────────────────

@dataclass
class PipelineConfig:
    input_dir: Path
    cei_root: Path
    intermediate_root: Path  # all stage-produced artifacts land under here
    final_root: Path         # composite mp4s + episode JSON per (target, ep)
    mask_root: Path          # <intermediate_root>/masks by default
    inpainted_root: Path     # <intermediate_root>/inpainted by default
    aligned_root: Path       # <intermediate_root>/aligned_<target> by default
    render_root: Path        # <intermediate_root>/renders by default

    source: str
    target: str
    cameras: list[str]
    sam3_checkpoint: Path
    sam3_prompt: str
    sam3_det_thresh: float
    sam3_keep_top_k: int
    sam3_prompt_frames: int
    sam3_det_thresh_by_camera: dict
    sam3_keep_top_k_by_camera: dict
    sam3_prompt_frames_by_camera: dict
    fallback_fx: Optional[float]
    fallback_fy: Optional[float]
    fallback_cx: Optional[float]
    fallback_cy: Optional[float]
    fallback_hfov_deg: float
    fallback_vfov_deg: float

    sam3_python: Path        # unified interpreter for every stage (SPACES env by default)
    robogs_python: Path      # override for the child gsplat 4drender.py process (defaults to sam3_python)
    robogs_root: Path        # RoboGS checkout (thirdparty/robogs); used by the resident render worker

    fit_seed_index: int      # which episode index seeds fit_cei per camera
    limits: dict[str, int]   # per-stage concurrency limits

    # Streaming, reuse-aware extrinsic estimation (per-episode, before render).
    # For each (episode, camera) the orchestrator copies a well-estimated pooled
    # extrinsic when its projection overlap clears the threshold, else treats the
    # camera as UNESTIMATED and fits a fresh one (warm-start GUI by default).
    ensure_extrinsics: bool = True
    # Where a FRESH extrinsic's warm start comes from: "gui" blocks on the browser
    # picker, "droid" seeds from DROID's own stored <cam>_cam_extrinsics and refines
    # it coarse+fine, so the whole stage is unattended.
    extrinsic_warm_start: str = "droid"
    # Where per-episode extrinsics live. Defaults to --intermediate_root, beside
    # that episode's masks / inpainted background / renders.
    extrinsic_root: Path = None  # type: ignore[assignment]
    dashboard: bool = True                # serve the live web dashboard
    dashboard_host: str = "0.0.0.0"
    dashboard_port: int = 8100
    dashboard_open: bool = True           # open it in a browser on start
    retry_failed_episodes: bool = False   # re-attempt episodes recorded as failed
    max_episode_frames: int = 4000        # exclude longer episodes (0 = no cap)
    resume_matrix_max: int = 200          # print the per-episode matrix up to this many
    targets: tuple = ()                   # every target embodiment to align+render
                                          # (defaults to just `target`)
    dashboard_url: Optional[str] = None   # filled in at runtime
    _dash_state: object = None            # DashboardState, when the dashboard is up
    gui_host: str = "0.0.0.0"
    gui_port: int = 8000

    fps: int = 30
    dry_run: bool = False
    persistent_workers: bool = False   # keep SAM3 resident across episodes (opt-in)
    robogs_jobs_dir: Optional[str] = None   # runtime: resident RoboGS render worker's file-queue dir
    robogs_jobs_dirs: dict = field(default_factory=dict)  # runtime: target -> queue dir
    sam3_compile: bool = False   # torch.compile the SAM3 backbone in the fused worker (opt-in)
    propainter_resize_ratio: float = 1.0   # <1 inpaints at reduced res then upsamples (opt-in speedup)
    # ProPainter's reader decodes the WHOLE clip into one tensor, so it dies
    # inside libswscale well below --max_episode_frames (which is sized for
    # SAM3's chunked VRAM use). Measured failures were 2,649-3,245 frames.
    propainter_max_decode_frames: int = 2000
    sam3_temporal_stride: int = 1          # segment every N-th frame + nearest-upsample masks (opt-in)
    wave_barrier: bool = False             # True: finish ALL prepares before ANY render (GUI modes)
    # Execution order across the DAG:
    #   "stage"  — STAGE-MAJOR (default): every stage runs to completion over the
    #              WHOLE dataset before the next one starts (droid2cei -> sam3 ->
    #              propainter -> align -> extrinsic -> render).
    #   "stream" — per-episode chains; all stages overlap across episodes.
    #   "wave"   — two waves: every episode's prepare, then every render.
    order: str = "stage"

    # Adaptive execution: GPU pool + multi-node sharding.
    gpus: list = field(default_factory=list)      # physical GPU tokens to schedule over
    jobs_per_gpu: int = 1                          # concurrent jobs allowed per GPU
    node: NodeContext = field(default_factory=NodeContext)  # this node's shard context
    node_barrier_timeout: float = 7200.0           # non-primary wait for shared extrinsic
    rank_exit_timeout: float = 86400.0             # hold a finished rank until peers finish


# ────────────────────────────────────────────────────────────────────
# Stage — semaphore-guarded subprocess launcher
# ────────────────────────────────────────────────────────────────────

@dataclass
class Stage:
    name: str
    sem: asyncio.Semaphore
    log_root: Path
    gpu: Optional[GpuScheduler] = None   # set for GPU-bound stages (pins CUDA_VISIBLE_DEVICES)
    dash: object = None                  # DashboardState, if the web dashboard is up

    async def run(self, tag: str, cmd: list[str], *, env: Optional[dict] = None,
                  cwd: Optional[Path] = None) -> int:
        async with self.sem:
            # For GPU-bound stages, reserve a device from the pool and pin the
            # child to it. When the scheduler is disabled (no GPU) acquire()
            # returns None and the child inherits the ambient environment.
            gpu_token = await self.gpu.acquire() if self.gpu is not None else None
            try:
                extra_env = dict(env or {})
                if gpu_token is not None:
                    extra_env["CUDA_VISIBLE_DEVICES"] = gpu_token
                log_path = self.log_root / f"{self.name}__{tag}.log"
                log_path.parent.mkdir(parents=True, exist_ok=True)
                on = f" gpu={gpu_token}" if gpu_token is not None else ""
                t0 = time.time()
                print(f"[{self.name}] START {tag}{on}", flush=True)
                if self.dash is not None:
                    self.dash.stage_event(self.name, tag, "START", gpu=gpu_token,
                                          log=str(log_path))
                with open(log_path, "wb") as logf:
                    proc = await asyncio.create_subprocess_exec(
                        *cmd,
                        stdout=logf,
                        stderr=asyncio.subprocess.STDOUT,
                        env={**os.environ, **extra_env},
                        cwd=str(cwd) if cwd else None,
                    )
                    try:
                        rc = await proc.wait()
                    except BaseException:
                        # Abort (Ctrl-C / cancel / error): kill the child so it is
                        # never orphaned (it holds the GPU / a GUI port). Use
                        # SIGKILL — a re-await here would just get re-cancelled, and
                        # we are tearing down anyway. Best-effort reap follows.
                        if proc.returncode is None:
                            with contextlib.suppress(ProcessLookupError):
                                proc.kill()
                            with contextlib.suppress(BaseException):
                                await asyncio.shield(proc.wait())
                        raise
                dt = time.time() - t0
                status = "OK" if rc == 0 else f"FAIL(rc={rc})"
                print(f"[{self.name}] {status} {tag}{on}  ({dt:.1f}s)  -> {log_path}", flush=True)
                if self.dash is not None:
                    self.dash.stage_event(self.name, tag, status, gpu=gpu_token,
                                          seconds=dt, log=str(log_path))
                return rc
            finally:
                if gpu_token is not None:
                    await self.gpu.release(gpu_token)


# ────────────────────────────────────────────────────────────────────
# Persistent worker (opt-in --persistent_workers) — keeps heavy models resident
# ────────────────────────────────────────────────────────────────────

class PersistentWorker:
    """A long-lived ``--serve`` subprocess that keeps its heavy model(s) resident
    and processes one JSON job per stdin line, writing a per-job ``<done>``
    result file (robust to torch's C-level stdout). ``submit`` is serialised by a
    lock — the models are single-GPU, so one job at a time is exactly the
    ``limit=1`` behaviour, minus the per-job reload.
    """

    def __init__(self, name: str, cmd: list[str], log_root: Path,
                 env: Optional[dict] = None):
        self.name = name
        self.cmd = list(cmd)
        self.log_root = log_root
        self.env = dict(env or {})   # e.g. {"CUDA_VISIBLE_DEVICES": "1"} to pin a GPU
        self.proc: Optional[asyncio.subprocess.Process] = None
        self.lock = asyncio.Lock()
        self._n = 0
        self._logf = None

    async def start(self) -> None:
        self.log_root.mkdir(parents=True, exist_ok=True)
        session_log = self.log_root / f"{self.name}_worker.log"
        self._logf = open(session_log, "ab")
        self.proc = await asyncio.create_subprocess_exec(
            *self.cmd, stdin=asyncio.subprocess.PIPE,
            stdout=self._logf, stderr=asyncio.subprocess.STDOUT,
            env={**os.environ, **self.env},
        )
        self.session_log = session_log
        on = f" gpu={self.env['CUDA_VISIBLE_DEVICES']}" if "CUDA_VISIBLE_DEVICES" in self.env else ""
        print(f"[{self.name}-worker] started (pid={self.proc.pid}){on}; log -> {session_log}",
              flush=True)

    @property
    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    def death_note(self) -> str:
        """Last few log lines, so a dead worker explains itself in the run log."""
        log = getattr(self, "session_log", None)
        if not log or not Path(log).is_file():
            return ""
        try:
            tail = Path(log).read_text(errors="replace").strip().splitlines()[-4:]
        except OSError:
            return ""
        return "\n".join(f"      | {ln}" for ln in tail)

    async def submit(self, tag: str, payload: dict) -> int:
        if self.proc is None or self.proc.returncode is not None:
            print(f"[{self.name}] FAIL {tag} (worker not running)", file=sys.stderr, flush=True)
            return 1
        async with self.lock:
            self._n += 1
            done = self.log_root / f".{self.name}_done_{self._n}"
            with contextlib.suppress(FileNotFoundError):
                done.unlink()
            log_path = self.log_root / f"{self.name}__{tag}.log"
            req = {**payload, "tag": tag, "log": str(log_path), "done": str(done)}
            t0 = time.time()
            print(f"[{self.name}] START {tag} (worker)", flush=True)
            try:
                self.proc.stdin.write((json.dumps(req) + "\n").encode())
                await self.proc.stdin.drain()
            except Exception as exc:
                print(f"[{self.name}] FAIL {tag} (worker write: {exc})", file=sys.stderr, flush=True)
                return 1
            while not done.exists():
                if self.proc.returncode is not None:
                    print(f"[{self.name}] FAIL {tag} (worker died rc={self.proc.returncode})",
                          file=sys.stderr, flush=True)
                    return 1
                await asyncio.sleep(0.15)
            try:
                rc = int(json.loads(done.read_text()).get("rc", 1))
            except Exception:
                rc = 1
            with contextlib.suppress(FileNotFoundError):
                done.unlink()
            dt = time.time() - t0
            status = "OK" if rc == 0 else f"FAIL(rc={rc})"
            print(f"[{self.name}] {status} {tag}  ({dt:.1f}s, worker)  -> {log_path}", flush=True)
            return rc

    async def stop(self) -> None:
        if self.proc is None:
            return
        with contextlib.suppress(Exception):
            if self.proc.returncode is None:
                self.proc.stdin.write(b'{"cmd": "shutdown"}\n')
                await self.proc.stdin.drain()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(self.proc.wait(), timeout=15)
        if self.proc is not None and self.proc.returncode is None:
            with contextlib.suppress(Exception):
                self.proc.kill()
        with contextlib.suppress(Exception):
            if self._logf:
                self._logf.close()


class WorkerPool:
    """A set of fused workers (one per GPU) exposing the same ``submit`` API as a
    single :class:`PersistentWorker`. Jobs are routed to whichever worker is free
    (a free-queue), so up to ``len(workers)`` jobs run concurrently — one per GPU
    — while each individual worker still serialises its own jobs. With a single
    worker this is behaviourally identical to a bare ``PersistentWorker``.
    """

    def __init__(self, workers: list[PersistentWorker]):
        self.workers = list(workers)
        self._free: asyncio.Queue = asyncio.Queue()

    async def start(self) -> None:
        for w in self.workers:
            await w.start()
            self._free.put_nowait(w)

    async def submit(self, tag: str, payload: dict) -> int:
        w = await self._free.get()
        try:
            return await w.submit(tag, payload)
        finally:
            self._free.put_nowait(w)

    @property
    def alive(self) -> bool:
        return any(w.alive for w in self.workers)

    def death_note(self) -> str:
        for w in self.workers:
            if not w.alive:
                return w.death_note()
        return ""

    async def stop(self) -> None:
        for w in self.workers:
            await w.stop()


def _fused_worker_cmd(cfg: "PipelineConfig") -> list[str]:
    """Command that starts the resident SAM3+ProPainter worker (fp16 inpaint)."""
    cmd = [str(cfg.sam3_python), "-u", "-m", "spaces.pipeline.fused_worker",
           "--serve", "--sam3_checkpoint", str(cfg.sam3_checkpoint), "--fp16"]
    if cfg.sam3_compile:
        cmd.append("--sam3_compile")
    return cmd


def _fused_payload(cfg: "PipelineConfig", ep: str, camera: str, *, inpaint: bool) -> dict:
    """Job for the fused worker: SAM3 masks (always) + ProPainter inpaint (opt)."""
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    video = ep_json.parent / f"{camera if camera != 'wrist' else 'wrist1'}.mp4"
    mask_out = _mask_dir_for(cfg.mask_root, cfg.cei_root, ep, camera).parent
    inpaint_out = layout.inpaint_dir(cfg.inpainted_root, _ep_rel(cfg.cei_root, ep), camera)
    return {
        "video": str(video),
        "mask_output_dir": str(mask_out),
        "inpaint_output_dir": str(inpaint_out),
        # Per-(episode,camera) frame cache. MUST be unique: the default
        # /tmp/sam3_frames_<video-stem> keys on the CAMERA name (ext1.mp4 -> "ext1"),
        # which is identical for every episode — so concurrent workers (one per GPU)
        # would share one directory and _extract_frames would even *reuse* another
        # episode's frames when the counts match, silently producing wrong masks.
        "frame_cache": str(mask_out / "frames"),
        "prompts": [cfg.sam3_prompt],
        "sam3_det_thresh": cfg.sam3_det_thresh_by_camera.get(camera, cfg.sam3_det_thresh),
        "sam3_keep_top_k": cfg.sam3_keep_top_k_by_camera.get(camera, cfg.sam3_keep_top_k),
        "sam3_prompt_frames": cfg.sam3_prompt_frames_by_camera.get(camera, cfg.sam3_prompt_frames),
        "sam3_temporal_stride": cfg.sam3_temporal_stride,
        "inpaint": bool(inpaint),
        "mask_dilation": 8,
        "resize_ratio": cfg.propainter_resize_ratio,
        "raft_iter": 32,
        "subvideo_length": 120,   # smallest that maintains quality (see configs/spaces.yaml note)
        "ref_stride": 15,
        "neighbor_length": 10,
    }


# ────────────────────────────────────────────────────────────────────
# Path helpers (match the CLIs' conventions)
# ────────────────────────────────────────────────────────────────────

def _iso_ep_name(ep_dir: Path) -> Optional[str]:
    """Given data/droid/<ep>/<ep>/, return the outer <ep> or None if not present."""
    if not ep_dir.is_dir():
        return None
    return ep_dir.name


def _cei_episode_json_for(cei_root: Path, ep: str) -> Path:
    """The CEI JSON droid2cei writes. droid2cei preserves the source dirname
    (which has colons in the timestamp), so we discover it by glob rather than
    guess. Returns a canonical-looking placeholder path if not found yet, so
    callers still get a Path object (existence checks will simply return False).
    """
    outer_dir = cei_root / ep
    if outer_dir.is_dir():
        cands = list(outer_dir.glob("*/*.json"))
        if cands:
            return cands[0]
    # Not converted yet — return a placeholder that won't accidentally match.
    return outer_dir / f"{ep}.json"


def _episode_inner(cei_root: Path, ep: str) -> str:
    """Return the inner dirname (with colons) for an episode, discovered from
    the CEI dataset. Falls back to ``ep`` if the CEI conversion hasn't happened
    yet."""
    outer = cei_root / ep
    if outer.is_dir():
        subs = [s.name for s in outer.iterdir() if s.is_dir()]
        if subs:
            return subs[0]
    return ep


def _ep_rel(cei_root: Path, ep: str) -> Path:
    """Per-episode relative path ``<outer>/<inner>`` for use with spaces.layout."""
    return Path(ep) / _episode_inner(cei_root, ep)


def _episode_dir(root: Path, cei_root: Path, ep: str) -> Path:
    """<root>/<outer>/<inner>/ — the per-episode subtree under any root."""
    return layout.episode_subtree(root, _ep_rel(cei_root, ep))


def _inpainted_mp4_for(inpainted_root: Path, cei_root: Path, ep: str, camera: str) -> Path:
    """<inpainted_root>/<ep>/<inner>/inpainted/<cam>/<video_stem>/inpaint_out.mp4"""
    return layout.inpaint_mp4(inpainted_root, _ep_rel(cei_root, ep), camera)


def _mask_dir_for(mask_root: Path, cei_root: Path, ep: str, camera: str) -> Path:
    """<mask_root>/<ep>/<inner>/masks/<cam>/masks/"""
    return layout.mask_dir(mask_root, _ep_rel(cei_root, ep), camera)


def _render_ext_json(cfg: "PipelineConfig", ep: str, camera: str) -> Optional[Path]:
    """The pose this episode should render with, highest confidence first.

    1. its OWN published pose under ``<extrinsic_root>/<ep>/<inner>/extrinsic/<cam>/``
    2. the dataset-level assignment in ``<cam>_ext_param/extrinsic_map.json``
    3. None -> let the renderer fall back to the shared pose itself

    Order matters: ``cmd_render`` passes the result as ``--ext_json``, which is the
    renderer's HIGHEST-precedence source, so handing it the dataset-level answer
    here would override the per-episode pose the extrinsic stage just published and
    silently render every episode with the shared rig pose.
    """
    per_ep = _episode_extrinsic_json(cfg, ep, camera)
    if per_ep.is_file():
        return per_ep
    if not cfg.ensure_extrinsics:
        return None
    from spaces.fitting.extrinsic_stream import resolve_episode_extrinsic
    try:
        return resolve_episode_extrinsic(
            cfg.cei_root, camera, _cei_episode_json_for(cfg.cei_root, ep))
    except Exception:  # noqa: BLE001 - no mapping yet; the renderer falls back
        return None


def _extrinsic_root(cfg: "PipelineConfig") -> Path:
    return Path(getattr(cfg, "extrinsic_root", None) or cfg.intermediate_root)


def _episode_extrinsic_json(cfg: "PipelineConfig", ep: str, camera: str) -> Path:
    """This episode's own fitted pose: ``<intermediate>/<ep>/<inner>/extrinsic/<cam>/``."""
    return layout.extrinsic_json(_extrinsic_root(cfg), _ep_rel(cfg.cei_root, ep), camera)


def _episode_extrinsic_overlay(cfg: "PipelineConfig", ep: str, camera: str) -> Path:
    return layout.extrinsic_overlay_mp4(_extrinsic_root(cfg),
                                        _ep_rel(cfg.cei_root, ep), camera)


def _extrinsic_json(cei_root: Path, camera: str) -> Path:
    return cei_root / f"{camera}_ext_param" / "extrinsic.json"


def _aligned_qpos(aligned_root: Path, cei_root: Path, ep: str, target: str) -> Path:
    """<aligned_root>/<ep>/<inner>/aligned/<target>/<inner>.qpos.npy.

    Keyed by target: masks and the inpainted background are shared across
    targets, but the retargeted trajectory is not."""
    return layout.aligned_qpos(aligned_root, _ep_rel(cei_root, ep),
                               _episode_inner(cei_root, ep), target)


def _robogs_worker_cmd(cfg: "PipelineConfig", jobs_dir: Path,
                       case: Optional[str] = None) -> list[str]:
    """Command that starts the resident RoboGS render worker (file-queue mode) for the
    target case. Static per-target paths (ply/stats/config/bind) are resolved from
    render_embodiment's case layout; each episode's render job supplies the fitted
    camera / trajectory / output dir."""
    from types import SimpleNamespace
    from spaces.rendering import render_embodiment as _re
    ns = SimpleNamespace(case=(case or cfg.target), robogs_root=str(cfg.robogs_root),
                         data_dir=None, semantic_ply=None, semantic_stats=None,
                         semantic_config=None, bind_pose=None, trajectory=None,
                         render_camera_source="fixed", render_camera_config=None, render_views=None)
    paths = _re._resolve_case(ns)
    return [str(cfg.robogs_python), "-u", "-m", "spaces.rendering.robogs_worker", "--serve",
            "--robogs_root", str(cfg.robogs_root),
            "--semantic_ply", str(paths["semantic_ply"]),
            "--semantic_stats", str(paths["semantic_stats"]),
            "--semantic_config", str(paths["semantic_config"]),
            "--bind_pose", str(paths["bind_pose"]),
            "--jobs_dir", str(jobs_dir)]


class _RoboGSResidentWorker:
    """Manages the resident RoboGS render worker(s) (file-queue). Started before
    the render wave so RoboGS (Gaussians + gsplat/mujoco/CUDA) loads ONCE and every
    episode's render is offloaded to it; render_cei_episode submits jobs via
    ``--robogs_jobs_dir``. On any startup failure we return False and the pipeline
    falls back to per-episode 4drender subprocesses.

    With multiple GPUs we spawn **one worker per GPU** (each pinned via
    CUDA_VISIBLE_DEVICES) all polling the SAME queue dir: jobs are claimed with an
    atomic ``rename``, so the queue self-balances and renders run len(gpus)-way
    concurrently instead of serialising on one card."""

    def __init__(self, cfg: "PipelineConfig", log_root: Path, tokens: Optional[list] = None,
                 case: Optional[str] = None):
        self.cfg = cfg
        self.case = case or cfg.target
        # One queue dir PER CASE. A worker holds one embodiment's Gaussians and the
        # job payload carries no case, so a shared queue would let a job be claimed
        # by a worker for the wrong robot.
        # The QUEUE is pod-local, not on the shared volume. Worker and client always
        # live in the same pod, so the handshake has no reason to cross a network
        # filesystem -- and on a networked filesystem it demonstrably does not hold: renders sat for
        # the full 1800 s submit timeout with the request never becoming visible to
        # the 48 workers polling the directory, which is what "stuck on rendering"
        # was. A rename is atomic locally, and metadata is immediately visible to
        # other processes on the same host.
        #
        # SPACES_ROBOGS_QUEUE_ROOT overrides (set it to a path under the mount to get
        # the old behaviour back). The worker LOGS stay beside the other pipeline
        # logs on the shared volume, since those are what you read afterwards.
        qroot = Path(os.environ.get("SPACES_ROBOGS_QUEUE_ROOT",
                                    Path(tempfile.gettempdir()) / "spaces_robogs_queue"))
        self.jobs_dir = qroot / log_root.name / f"robogs_jobs_{self.case}"
        self.log_dir = log_root
        self.tokens: list = list(tokens or [None])
        self.procs: list = []
        self._logfs: list = []

    async def start(self) -> bool:
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        for stale in self.jobs_dir.glob(".ready*"):
            with contextlib.suppress(FileNotFoundError):
                stale.unlink()
        with contextlib.suppress(FileNotFoundError):
            (self.jobs_dir / ".shutdown").unlink()
        try:
            base_cmd = _robogs_worker_cmd(self.cfg, self.jobs_dir, case=self.case)
        except Exception as exc:
            print(f"[robogs-worker] cannot resolve case '{self.case}' ({exc}); "
                  f"renders will use per-episode subprocesses", file=sys.stderr, flush=True)
            return False
        for i, tok in enumerate(self.tokens):
            env = {**os.environ}
            if tok is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(tok)
            if len(self.tokens) > 1:      # avoid CPU thread thrash across workers
                per = max(1, (os.cpu_count() or 8) // (2 * len(self.tokens)))
                env.update({"OMP_NUM_THREADS": str(per), "MKL_NUM_THREADS": str(per),
                            "OPENBLAS_NUM_THREADS": str(per)})
            # Own init dir per worker (the Runner writes into it at construction).
            cmd = base_cmd + ["--init_output_dir", str(self.jobs_dir / f"init_{i}")]
            logf = open(self.log_dir / f"robogs_{self.case}_{i}_worker.log", "ab")
            self._logfs.append(logf)
            self.procs.append(await asyncio.create_subprocess_exec(
                *cmd, stdin=asyncio.subprocess.DEVNULL, stdout=logf,
                stderr=asyncio.subprocess.STDOUT, env=env))
        # Wait for every worker to report ready (up to ~5 min to import + build).
        pending = {p.pid for p in self.procs}
        for _ in range(1500):
            pending = {pid for pid in pending
                       if not (self.jobs_dir / f".ready_{pid}").exists()}
            if not pending:
                on = ",".join(str(t) for t in self.tokens if t is not None)
                print(f"[robogs-worker] <{self.case}> {len(self.procs)} resident render "
                      f"worker(s) ready "
                      f"(pids={[p.pid for p in self.procs]}"
                      f"{f'; gpus={on}' if on else ''}); jobs_dir={self.jobs_dir}", flush=True)
                return True
            if all(p.returncode is not None for p in self.procs):
                print("[robogs-worker] worker(s) exited during startup; falling back to "
                      "per-episode subprocess renders", file=sys.stderr, flush=True)
                return False
            await asyncio.sleep(0.2)
        # Partial success is still usable: the queue is shared, so any ready worker
        # will drain it. Only give up if none came up.
        alive = [p.pid for p in self.procs if (self.jobs_dir / f".ready_{p.pid}").exists()]
        if alive:
            print(f"[robogs-worker] only {len(alive)}/{len(self.procs)} worker(s) ready; "
                  f"continuing with those", file=sys.stderr, flush=True)
            return True
        print("[robogs-worker] worker(s) not ready in time; falling back", file=sys.stderr, flush=True)
        return False

    async def stop(self) -> None:
        with contextlib.suppress(Exception):
            (self.jobs_dir / ".shutdown").write_text("1")
        for p in self.procs:
            with contextlib.suppress(Exception):
                await asyncio.wait_for(p.wait(), timeout=20)
            if p.returncode is None:
                with contextlib.suppress(Exception):
                    p.kill()
        for logf in self._logfs:
            with contextlib.suppress(Exception):
                logf.close()


def _render_out_dir(render_root: Path, cei_root: Path, ep: str, target: str, camera: str) -> Path:
    """<render_root>/<ep>/<inner>/renders/<target>_<cam>/"""
    return layout.render_dir(render_root, _ep_rel(cei_root, ep), target, camera)


# ────────────────────────────────────────────────────────────────────
# Discovery
# ────────────────────────────────────────────────────────────────────

def discover_raw_episodes(input_dir: Path) -> list[str]:
    """A raw DROID episode is a directory ``<input_dir>/<ep>/<ep>/`` holding
    ``trajectory.h5`` and ``recordings/``. Returns the outer <ep> names in
    alphabetical order for reproducibility.

    Probed CONCURRENTLY because this is latency-bound, not bandwidth-bound: the
    serial version cost one ``is_dir`` + ``iterdir`` + ``is_dir`` + ``is_file`` per
    episode, i.e. ~40k sequential metadata round-trips for 10k episodes, which on a
    network mount (~47 ms each, measured) is tens of minutes of doing nothing --
    paid again on every node and every resume. Only the top-level listing stays
    serial.

    ``inner.is_dir()`` is gone on purpose: ``(inner / "trajectory.h5").is_file()``
    already implies it, saving another round-trip per episode.
    """
    import concurrent.futures as _cf

    try:
        outers = sorted(input_dir.iterdir())
    except OSError:
        return []

    def _episode_name(outer: Path) -> Optional[str]:
        try:
            for inner in outer.iterdir():
                if (inner / "trajectory.h5").is_file():
                    return outer.name
        except OSError:
            return None            # not a directory, or unreadable
        return None

    workers = max(1, int(os.environ.get("SPACES_DISCOVER_WORKERS", "32")))
    with _cf.ThreadPoolExecutor(max_workers=workers) as pool:
        found = list(pool.map(_episode_name, outers))   # map preserves input order
    return [n for n in found if n]


def probe_many(items: list, predicate, workers: Optional[int] = None) -> list:
    """Evaluate a resume predicate over many items CONCURRENTLY, in input order.

    Every ``_*_done`` predicate is one or more filesystem round-trips, and the
    orchestrator evaluates them per item to build each phase's to-do list. That is
    latency-bound work, not bandwidth-bound: on a cross-region network mount each
    stat costs ~47 ms (measured), so a 10k-episode dataset spends TENS OF MINUTES
    per phase deciding what to skip, with the GPUs idle. The same sweep on a
    same-cluster mount takes seconds, which is why this only shows up when the
    volume is remote.

    Concurrency is the whole fix -- the operations are independent and the GIL is
    released during a stat -- so this exists purely to stop serialising them.
    ``SPACES_PROBE_WORKERS`` tunes the width (default 48).
    """
    import concurrent.futures as _cf

    if not items:
        return []
    n = workers or max(1, int(os.environ.get("SPACES_PROBE_WORKERS", "48")))
    if len(items) == 1 or n == 1:
        return [predicate(x) for x in items]
    with _cf.ThreadPoolExecutor(max_workers=min(n, len(items))) as pool:
        return list(pool.map(predicate, items))      # map preserves input order


def select_todo(items: list, predicate) -> list:
    """The items whose predicate is falsey — i.e. the work still to do."""
    return [it for it, done in zip(items, probe_many(items, predicate)) if not done]


# ── CEI frame counts, for verifying mask COMPLETENESS ────────────────────────
# Keyed by "<outer>/<inner>" and cached on disk. Deliberately NOT reusing
# episode_lengths.json: that holds the RAW trajectory length, which is one frame
# longer than the CEI video (measured: raw 317 / cei 316, consistently, because
# droid2cei aligns the cameras to the wrist timestamps and drops what does not
# align). The CEI JSON's frame count equals the mp4's and the mask count exactly,
# so it is the only source that can decide completeness.
_CEI_FRAMES_CACHE: dict = {}


def cei_frame_counts(cei_root: Path) -> dict:
    """``"<outer>/<inner>" -> frames`` for a CEI root, memoised and disk-cached.

    Returns ``{}`` when the cache file does not exist yet, which callers must treat
    as "unknown" rather than "zero" -- see :func:`_mask_done`.
    """
    key = str(cei_root)
    if key in _CEI_FRAMES_CACHE:
        return _CEI_FRAMES_CACHE[key]
    out: dict = {}
    path = Path(cei_root) / "cei_frame_counts.json"
    if path.is_file():
        try:
            blob = json.loads(path.read_text())
            if isinstance(blob.get("frames"), dict):
                out = {k: int(v) for k, v in blob["frames"].items()}
        except Exception:  # noqa: BLE001 - a bad cache must not stop a run
            out = {}
    _CEI_FRAMES_CACHE[key] = out
    return out


def build_cei_frame_counts(cfg: "PipelineConfig", episodes: list[str]) -> dict:
    """Measure and cache the CEI frame count of every episode.

    Why this exists. SAM3 writes one mask per frame, so a run killed part-way leaves
    a mask directory that the resume predicate USED to accept, because it only asked
    whether ANY png was there. ProPainter then indexes a mask per frame and dies with
    a bare ``IndexError: list index out of range`` -- and because the sam3 stage still
    reported the pair as done, it failed on every retry forever. Measured on batch3:
    75 of 19,932 pairs, one of them holding a single mask for 409 frames.

    Detecting that needs the expected count, and it has to be cheap: the predicate is
    evaluated per (episode, camera) on a network mount. So the counts are read once,
    concurrently, and cached -- after which the check costs one directory listing,
    which the predicate was doing anyway.
    """
    cache = dict(cei_frame_counts(cfg.cei_root))
    rels = {}
    for ep in episodes:
        j = _cei_episode_json_for(cfg.cei_root, ep)
        rels[ep] = f"{ep}/{j.parent.name}" if j.is_file() else None
    todo = [(ep, r) for ep, r in rels.items() if r and r not in cache]
    if todo:
        import concurrent.futures as _cf

        def _count(item):
            ep, rel = item
            try:
                blob = json.loads(_cei_episode_json_for(cfg.cei_root, ep).read_text())
                fr = blob.get("frames")
                return rel, (len(fr) if isinstance(fr, list) else -1)
            except Exception:
                return rel, -1          # unknown: never treated as incomplete
        print(f"[prep] measuring CEI frame count of {len(todo)} episode(s) "
              f"(cached afterwards; used to verify mask completeness)…", flush=True)
        with _cf.ThreadPoolExecutor(max_workers=32) as pool:
            for rel, n in pool.map(_count, todo):
                cache[rel] = n
        try:
            path = Path(cfg.cei_root) / "cei_frame_counts.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(
                {"format": "cei_frame_counts", "frames": cache,
                 "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=0))
            tmp.replace(path)
        except Exception as exc:  # noqa: BLE001 - a cache miss is not fatal
            print(f"[prep] could not write cei_frame_counts.json: {exc}", file=sys.stderr)
    _CEI_FRAMES_CACHE[str(cfg.cei_root)] = cache
    return cache


def episode_frame_counts(cfg: PipelineConfig, episodes: list[str]) -> dict[str, int]:
    """episode -> frame count, read from ``trajectory.h5`` and cached.

    The count comes from the RAW episode rather than the CEI JSON, because the cap
    has to apply BEFORE droid2cei: re-encoding three videos of a 34k-frame episode
    costs many minutes and produces something no later stage can process anyway.

    Cached in ``<cei_root>/episode_lengths.json``, keyed by episode, because on a
    network mount 11k h5 opens is minutes of pure latency and the length of a
    recording never changes. Read in parallel for the same reason.
    """
    cache_path = Path(cfg.cei_root) / "episode_lengths.json"
    cache: dict[str, int] = {}
    if cache_path.is_file():
        try:
            blob = json.loads(cache_path.read_text())
            if isinstance(blob.get("frames"), dict):
                cache = {k: int(v) for k, v in blob["frames"].items()}
        except Exception:
            cache = {}
    todo = [ep for ep in episodes if ep not in cache]
    if todo:
        import concurrent.futures as _cf

        def _count(ep: str) -> tuple[str, int]:
            try:
                import h5py
                h5 = next(iter(sorted((cfg.input_dir / ep).glob("*/trajectory.h5"))), None)
                if h5 is None:
                    return ep, -1
                with h5py.File(h5, "r") as f:
                    return ep, len(f["observation/robot_state/joint_positions"])
            except Exception:
                return ep, -1          # unreadable: -1 means "unknown", never capped
        print(f"[prep] measuring length of {len(todo)} episode(s) (cached afterwards)…",
              flush=True)
        with _cf.ThreadPoolExecutor(max_workers=32) as pool:
            for ep, n in pool.map(_count, todo):
                cache[ep] = n
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic: every node measures before sharding, so without the rename a
            # concurrent reader can see a half-written file (harmless -- it just
            # re-measures -- but avoidable).
            tmp = cache_path.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(
                {"format": "cei_episode_lengths", "frames": cache,
                 "updated": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=0))
            tmp.replace(cache_path)
        except Exception as exc:  # noqa: BLE001 - a cache miss is not fatal
            print(f"[prep] could not write {cache_path}: {exc}", file=sys.stderr)
    return {ep: cache.get(ep, -1) for ep in episodes}


def filter_long_episodes(cfg: PipelineConfig,
                         episodes: list[str]) -> tuple[list[str], dict[str, str]]:
    """Drop episodes longer than ``--max_episode_frames``. Returns (kept, excluded).

    SAM3 and ProPainter both hold the WHOLE clip resident, so their memory grows
    linearly with frame count and neither chunks it: SAM3 measures 5.5 GiB +
    7.4 MiB/frame of VRAM (frames live at 1008x1008 fp16 with
    ``offload_video_to_cpu=False``), and ProPainter is worse at ~16 MiB/frame
    because it concatenates the full forward and backward flow fields. A long
    episode therefore does not run slowly, it dies with an OOM part-way through a
    stage -- so it is excluded up front, visibly, instead of failing mid-run.

    An episode whose length could not be read (-1) is KEPT: refusing to process
    data because a file could not be opened would be worse than trying.
    """
    if cfg.max_episode_frames <= 0:
        return episodes, {}
    counts = episode_frame_counts(cfg, episodes)
    kept, excluded = [], {}
    for ep in episodes:
        n = counts.get(ep, -1)
        if n > cfg.max_episode_frames:
            excluded[ep] = (f"{n} frames exceeds --max_episode_frames "
                            f"{cfg.max_episode_frames} (SAM3 needs ~"
                            f"{(5.5 + 7.4 * n / 1024):.0f} GiB VRAM, ProPainter more)")
        else:
            kept.append(ep)
    return kept, excluded


def view_only_watch(cfg: PipelineConfig, state, interval: float = 10.0,
                   limit: int = 300) -> None:
    """Reconstruct live stage activity from the per-item logs on the shared tree.

    The dashboard's progress panel is normally fed by ``stage_event()`` calls from
    the orchestrator, which live in ITS process memory -- so a viewer on another
    machine sees an empty panel however often it polls. But every stage writes
    ``_pipeline_logs/<run>/<stage>__<tag>.log`` as it goes, on the same shared
    filesystem, so the activity is observable: a log touched recently is an item in
    flight, one that has gone quiet is finished.

    That inference is a proxy, not a report: a crashed stage also stops touching its
    log, so "done" here means "no longer writing". The resume matrix beside it is
    authoritative, since it reads the actual artefacts.
    """
    import os as _os
    import threading

    logs_root = Path(cfg.intermediate_root) / "_pipeline_logs"
    seen: dict[str, str] = {}

    def _loop() -> None:
        while True:
            try:
                runs = [d for d in _os.scandir(logs_root) if d.is_dir()]
                if runs:
                    latest = max(runs, key=lambda d: d.name).path
                    rows = []
                    for e in _os.scandir(latest):
                        if e.name.endswith(".log") and "__" in e.name:
                            try:
                                rows.append((e.stat().st_mtime, e.name))
                            except OSError:
                                pass
                    now = time.time()
                    for mtime, name in sorted(rows, reverse=True)[:limit]:
                        stage, _, tag = name[:-4].partition("__")
                        # START/OK are the statuses the dashboard's counters key
                        # on, so use those rather than inventing new labels.
                        status = "START" if now - mtime < interval * 3 else "OK"
                        if seen.get(name) != status:
                            seen[name] = status
                            state.stage_event(stage, tag, status)
            except FileNotFoundError:
                pass
            except Exception:      # noqa: BLE001 - a viewer must never die
                pass
            time.sleep(interval)

    threading.Thread(target=_loop, daemon=True, name="view-only-watch").start()
    print(f"[stream] watching {logs_root} for live stage activity "
          f"(every {interval:g}s, newest {limit})", flush=True)


# ────────────────────────────────────────────────────────────────────
# Stage command builders
# ────────────────────────────────────────────────────────────────────

def cmd_droid2cei(cfg: PipelineConfig, ep: str) -> list[str]:
    # Passing the full dataset root (not the single-episode dir) preserves the
    # outer/inner directory structure droid2cei's discovery produces
    # (data/droid_cei/<outer>/<inner>/<inner>.json). --continue_on_error means
    # already-converted siblings are skipped instead of failing the whole run.
    return [str(cfg.sam3_python), "-u", "-m", "spaces.dataset.droid2cei",
            "--input_dir", str(cfg.input_dir), "--output_dir", str(cfg.cei_root),
            "--continue_on_error"]


def cmd_droid2cei_episode(cfg: PipelineConfig, ep: str) -> list[str]:
    # Convert ONE raw episode, preserving the outer/inner structure:
    #   data/droid/<ep>/<inner>/  ->  data/droid_cei/<ep>/<inner>/
    # Pointing --input_dir at data/droid/<ep> makes droid2cei's rel path the
    # <inner> dir, and --output_dir data/droid_cei/<ep> restores <ep>/<inner>.
    # One process per episode lets prep parallelise conversion (limit_droid2cei).
    return [str(cfg.sam3_python), "-u", "-m", "spaces.dataset.droid2cei",
            "--input_dir", str(cfg.input_dir / ep),
            "--output_dir", str(cfg.cei_root / ep),
            "--continue_on_error"]


def cmd_sam3(cfg: PipelineConfig, ep: str, camera: str) -> list[str]:
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    video = ep_json.parent / f"{camera if camera != 'wrist' else 'wrist1'}.mp4"
    # SAM3 writes masks/*.png under --output_dir, so point --output_dir at
    # the parent of that (mask_dir with the "/masks" trimmed).
    out_dir = _mask_dir_for(cfg.mask_root, cfg.cei_root, ep, camera).parent
    det = cfg.sam3_det_thresh_by_camera.get(camera, cfg.sam3_det_thresh)
    ktk = cfg.sam3_keep_top_k_by_camera.get(camera, cfg.sam3_keep_top_k)
    pf = cfg.sam3_prompt_frames_by_camera.get(camera, cfg.sam3_prompt_frames)
    return [str(cfg.sam3_python), "-u", "-m", "spaces.masking.obtain_mask",
            "--video", str(video),
            "--output_dir", str(out_dir),
            "--sam3_checkpoint", str(cfg.sam3_checkpoint),
            "--prompts", cfg.sam3_prompt,
            "--sam3_det_thresh", str(det),
            "--sam3_keep_top_k", str(ktk),
            "--sam3_prompt_frames", str(pf),
            "--sam3_temporal_stride", str(cfg.sam3_temporal_stride),
            # Unique per (episode, camera) — the default cache keys on the video
            # stem (= camera name), which collides across episodes as soon as
            # limit_sam3 > 1 (the multi-GPU default). See _fused_payload.
            "--frame_cache", str(out_dir / "frames")]


def cmd_propainter(cfg: PipelineConfig, ep: str, camera: str) -> list[str]:
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    mask_dir = _mask_dir_for(cfg.mask_root, cfg.cei_root, ep, camera)
    # ProPainter writes <output_dir>/<video_stem>/inpaint_out.mp4, so point
    # --output_dir at the parent of that inner subdir.
    inpaint_mp4 = _inpainted_mp4_for(cfg.inpainted_root, cfg.cei_root, ep, camera)
    out_dir = inpaint_mp4.parent.parent
    return [str(cfg.sam3_python), "-u", "-m", "spaces.inpainting.inpainting",
            "--video", str(ep_json.parent / f"{camera if camera != 'wrist' else 'wrist1'}.mp4"),
            "--mask_dir", str(mask_dir),
            "--output_dir", str(out_dir),
            # ProPainter quality knobs (mask_dilation, raft_iter, subvideo_length,
            # ref_stride, neighbor_length, ...) come from the
            # ``inpainting.inpainting`` config section, propagated via $SPACES_CONFIG.
            # Only what the orchestrator itself owns is passed explicitly.
            "--resize_ratio", str(cfg.propainter_resize_ratio),
            "--max_decode_frames", str(cfg.propainter_max_decode_frames),
            "--fp16", "--continue_on_error"]


def cmd_fit_cei(cfg: PipelineConfig, ep: str, camera: str) -> list[str]:
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    args = [str(cfg.sam3_python), "-u", "-m", "spaces.fitting.fit_cei",
            "--episode_json", str(ep_json), "--mask_root", str(cfg.mask_root),
            "--camera", camera,
            # Same warm-start source and per-episode destination as the ensure
            # path (cmd_ensure_extrinsic). Without these, --no_ensure_extrinsics
            # would silently fall back to blocking on the browser picker and write
            # the pose dataset-wide instead of under the episode.
            "--warm_start", cfg.extrinsic_warm_start,
            "--extrinsic_root", str(_extrinsic_root(cfg))]
    args += _warmstart_server_args(cfg)
    if camera in ("ext1", "ext2"):
        # Only pass explicit fallback intrinsics if the user set them; otherwise
        # fit_cei derives them from the JSON source/output size + FoV.
        for flag, val in (("--fallback_fx", cfg.fallback_fx), ("--fallback_fy", cfg.fallback_fy),
                          ("--fallback_cx", cfg.fallback_cx), ("--fallback_cy", cfg.fallback_cy)):
            if val is not None:
                args += [flag, str(val)]
        args += ["--fallback_hfov_deg", str(cfg.fallback_hfov_deg),
                 "--fallback_vfov_deg", str(cfg.fallback_vfov_deg)]
    return args


def cmd_align(cfg: PipelineConfig, ep: Optional[str] = None) -> list[str]:
    # Per-frame full-DoF CEI alignment (the default in align_dataset). All 23
    # target DoFs are optimised via SequentialCEI on the whole trajectory;
    # the arm is not copied through. With ``ep`` set, only that episode is
    # aligned (streaming mode); otherwise the whole dataset is aligned.
    # Alignment knobs (per_frame_epochs, downsample_ratio, smooth, the chamfer /
    # EMD weights, ...) are NOT hardcoded here: they come from the
    # ``cei.align_dataset`` section of the YAML config, which this run propagates
    # to the child via $SPACES_CONFIG. Passing them explicitly would silently
    # override whatever the user configured.
    args = [str(cfg.sam3_python), "-u", "-m", "spaces.cei.align_dataset",
            "--in_root", str(cfg.cei_root), "--out_root", str(cfg.aligned_root),
            "--source", cfg.source, "--target", cfg.target]
    if ep is not None:
        args += ["--episode_json", str(_cei_episode_json_for(cfg.cei_root, ep))]
    return args


def _worker_usable(worker, cfg: "PipelineConfig", where: str) -> bool:
    """Is the optional fused worker alive? If not, say so once and degrade.

    ``--persistent_workers`` is an *optimisation* (it keeps SAM3 + ProPainter
    resident). A worker that dies — e.g. its import of triton blows up, which has
    been seen transiently — must not take the run down with it: the plain
    ``sam3 -> propainter`` subprocess path produces identical artefacts, just
    slower. So every use site checks liveness and falls back.
    """
    if worker is None:
        return False
    if worker.alive:
        return True
    if not getattr(cfg, "_worker_dead_reported", False):
        cfg._worker_dead_reported = True
        note = worker.death_note()
        print(f"[stream] the resident fused worker is not running ({where}); "
              f"falling back to separate sam3 + propainter subprocesses for the "
              f"rest of the run (same outputs, slower).", file=sys.stderr, flush=True)
        if note:
            print(f"[stream] last lines of the worker log:\n{note}",
                  file=sys.stderr, flush=True)
        dash = getattr(cfg, "_dash_state", None)
        if dash is not None:
            dash.note("fused worker died — falling back to separate sam3 + "
                      "propainter subprocesses", stage="sam3")
    return False


def _warmstart_server_args(cfg: PipelineConfig) -> list[str]:
    """Route warm-start picks through the dashboard when it is running."""
    return (["--warmstart_server", cfg.dashboard_url] if cfg.dashboard_url else [])


def cmd_ensure_extrinsic(cfg: PipelineConfig, ep: str, camera: str) -> list[str]:
    """Streaming reuse-aware extrinsic ensure for ONE (episode, camera).

    Copies a well-estimated pooled extrinsic when this episode's projection
    overlap clears the threshold, else fits a fresh one (warm-start GUI by
    default — BLOCKS for a human pick, then CMA-ES refine). Reads/updates
    <camera>_ext_param/extrinsic_map.json.
    """
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    # Per-episode estimation, resumed from the published pose. No pool thresholds,
    # no reuse/refit tiering -- see fit_cei._stream_main.
    args = [str(cfg.sam3_python), "-u", "-m", "spaces.fitting.fit_cei", "--stream",
            "--episode_json", str(ep_json), "--mask_root", str(cfg.mask_root),
            "--camera", camera, "--skip_existing",
            "--warm_start", cfg.extrinsic_warm_start,
            "--extrinsic_root", str(_extrinsic_root(cfg)),
            "--gui_host", cfg.gui_host, "--gui_port", str(cfg.gui_port)]
    args += _warmstart_server_args(cfg)
    if camera in ("ext1", "ext2"):
        for flag, val in (("--fallback_fx", cfg.fallback_fx), ("--fallback_fy", cfg.fallback_fy),
                          ("--fallback_cx", cfg.fallback_cx), ("--fallback_cy", cfg.fallback_cy)):
            if val is not None:
                args += [flag, str(val)]
        args += ["--fallback_hfov_deg", str(cfg.fallback_hfov_deg),
                 "--fallback_vfov_deg", str(cfg.fallback_vfov_deg)]
    return args


def cmd_render(cfg: PipelineConfig, ep: str, camera: "str | list[str]",
               ext_json: "Optional[Path | dict]" = None) -> list[str]:
    """One RoboGS render job. ``camera`` may be a single camera OR several.

    Passing several is how an episode's cameras share their per-frame work: the eval
    loop is frame-outer / view-inner, so the MuJoCo FK + Gaussian deformation -- 53%
    of a render, measured -- happens once for the whole set instead of once per
    camera, making a pair cost ``deform + 2xrender`` instead of ``2x(deform +
    render)``.

    The single-camera command is unchanged: with one camera the job still addresses
    that camera's own ``--output_dir`` / ``--inpainted_mp4`` / ``--ext_json``. Several
    cameras cannot be named by one path, so the job is given the ROOTS instead and
    derives each camera's dir from the same ``spaces.layout`` the orchestrator uses --
    the artifacts, and therefore every resume probe keyed on them, are identical
    either way.
    """
    cams = [camera] if isinstance(camera, str) else list(camera)
    if not cams:
        raise ValueError("cmd_render needs at least one camera")
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    cmd = [str(cfg.sam3_python), "-u", "-m", "spaces.rendering.render_cei_episode",
           "--episode_json", str(ep_json),
           "--target", cfg.target,
           "--in_root", str(cfg.cei_root),
           "--aligned_root", str(cfg.aligned_root),
           "--mask_root", str(cfg.mask_root),
           "--inpainted_root", str(cfg.inpainted_root),
           "--extrinsic_root", str(_extrinsic_root(cfg)),
           "--python", str(cfg.robogs_python),
           "--robogs_root", str(cfg.robogs_root),
           "--export_video", "--composite"]
    if isinstance(ext_json, dict):
        ext_json = ext_json.get(cams[0]) if len(cams) == 1 else dict(ext_json)
    if len(cams) == 1:
        cmd += ["--camera", cams[0],
                "--output_dir", str(_render_out_dir(cfg.render_root, cfg.cei_root, ep,
                                                    cfg.target, cams[0])),
                "--inpainted_mp4", str(_inpainted_mp4_for(cfg.inpainted_root, cfg.cei_root,
                                                          ep, cams[0]))]
        if ext_json is not None:
            cmd += ["--ext_json", str(ext_json)]
    else:
        cmd += ["--cameras", *cams, "--render_root", str(cfg.render_root)]
        by_cam = [f"{c}={ext_json[c]}" for c in cams
                  if isinstance(ext_json, dict) and ext_json.get(c) is not None]
        if by_cam:
            cmd += ["--ext_json_by_camera", *by_cam]
    if getattr(cfg, "robogs_jobs_dir", None):
        cmd += ["--robogs_jobs_dir", str(cfg.robogs_jobs_dir)]
    return cmd


# ────────────────────────────────────────────────────────────────────
# Existence checks (idempotent re-runs)
# ────────────────────────────────────────────────────────────────────

def _cei_done(cfg, ep): return _cei_episode_json_for(cfg.cei_root, ep).is_file()
def _mask_done(cfg, ep, cam):
    """Are this pair's SAM3 masks present AND complete?

    Completeness, not mere existence: SAM3 writes one mask per frame, so an
    interrupted run leaves a directory that "has masks" but kills ProPainter, which
    indexes a mask per video frame. Accepting those is why 75 pairs on batch3 failed
    inpainting on every retry while the sam3 stage reported nothing to do.

    The expected count comes from the memoised CEI frame-count cache, so this costs
    one directory listing. When the count is UNKNOWN -- no cache yet, or an episode
    whose JSON could not be read (-1) -- it falls back to the old existence test:
    an unreadable JSON must not silently condemn every mask in the dataset to be
    recomputed.
    """
    d = _mask_dir_for(cfg.mask_root, cfg.cei_root, ep, cam)
    if not d.is_dir():
        return False
    n = sum(1 for _ in d.glob("*.png"))
    if n == 0:
        return False
    j = _cei_episode_json_for(cfg.cei_root, ep)
    expected = cei_frame_counts(cfg.cei_root).get(f"{ep}/{j.parent.name}", -1)
    if expected is None or expected < 1:
        return True                     # unknown -> old behaviour
    return n >= expected
def _inpaint_done(cfg, ep, cam):
    return _inpainted_mp4_for(cfg.inpainted_root, cfg.cei_root, ep, cam).is_file()


def _drop_undecodable(cfg, pairs: list) -> tuple[list, list]:
    """Split ``(episode, camera)`` pairs into (attemptable, skipped-as-undecodable).

    ProPainter's reader (``torchvision.io.read_video``) decodes the WHOLE clip into
    one in-memory tensor, which dies inside libswscale on two shapes of clip -- both
    properties of the recording, so retrying never helps:

    * very long ones. Measured on batch4/batch5, the failures were at the 99.7-100th
      percentile of episode length (2,649-3,245 frames against a median of ~200) and
      failed identically on every run, on both cameras. ``--max_episode_frames``
      admits them because it is sized for SAM3, which chunks its VRAM use;
    * degenerate 1-frame ones.

    Without this they are retried on every restart forever, each costing ~20s x 2
    cameras and burning a GPU slot to produce the same opaque swscaler error. Skipping
    them here says so ONCE, with the frame count, and lets the run get on with the
    99.7% that works -- the composite stage already falls back when a background is
    missing, so a skipped pair degrades rather than breaking.
    """
    cap = getattr(cfg, "propainter_max_decode_frames", 0) or 0
    counts = cei_frame_counts(cfg.cei_root)
    keep, skip = [], []
    for ep, cam in pairs:
        j = _cei_episode_json_for(cfg.cei_root, ep)
        n = counts.get(f"{ep}/{j.parent.name}", -1)
        if n == 1 or (cap and n > cap):
            skip.append((ep, cam, n))
        else:
            keep.append((ep, cam))
    if skip:
        by_ep = {}
        for ep, cam, n in skip:
            by_ep.setdefault((ep, n), []).append(cam)
        print(f"[stream] propainter: SKIPPING {len(skip)} pair(s) across "
              f"{len(by_ep)} episode(s) that ProPainter's reader cannot decode "
              f"(1-frame, or over --propainter_max_decode_frames {cap}); "
              f"the composite falls back for these:", flush=True)
        for (ep, n), cams in sorted(by_ep.items())[:10]:
            why = "single frame" if n == 1 else f"{n} frames > {cap}"
            print(f"[stream]   {ep} [{'+'.join(sorted(cams))}]: {why}", flush=True)
        if len(by_ep) > 10:
            print(f"[stream]   … and {len(by_ep) - 10} more", flush=True)
    return keep, skip
def _extrinsic_done(cfg, cam) -> bool:
    """Is the dataset-level (seed / fallback) pose fitted?

    Per-episode state is NOT this: use :func:`_extrinsic_step_done`, which is what
    the resume logic keys on.
    """
    return _extrinsic_json(cfg.cei_root, cam).is_file()


def _extrinsic_step_done(cfg, ep, cam) -> bool:
    """Has the extrinsic step finished for this (episode, camera)?

    Keyed on the PUBLISHED per-episode pose, not on ``extrinsic_map.json``. That
    file is the artifact the renderer reads and the dashboard shows, so its
    presence is what "done" means; the mapping is bookkeeping for the pool.

    Two consequences, both wanted:

    * deleting ``extrinsic_map.json`` (e.g. to drop a large pool when turning
      reuse off) no longer forces a re-fit of episodes that already have a pose;
    * a mapping entry alone never counts as done -- that was the bug where an
      episode decided in an earlier run was skipped forever and its pose and
      overlay were never written.
    """
    return _episode_extrinsic_usable(_episode_extrinsic_json(cfg, ep, cam))


def _episode_extrinsic_usable(path: Path) -> bool:
    """Does this file hold a pose a renderer could actually use?

    A bare ``is_file()`` would accept a truncated or half-written JSON as "done"
    and then fail at render time, so parse it and require the pose matrix.
    """
    try:
        blob = json.loads(path.read_text())
    except Exception:  # noqa: BLE001 - missing, truncated or not JSON
        return False
    T = blob.get("T_cam_in_urdf_root") or blob.get("T_cam_in_root")
    return isinstance(T, list) and len(T) == 4


def _align_done(cfg):
    """Any episode aligned for THIS target (another target's does not count)."""
    return any(cfg.aligned_root.rglob(f"aligned/{cfg.target}/*.qpos.npy"))
def _align_done_ep(cfg, ep):
    """Per-episode: the aligned qpos for this episode AND this target exists.

    A legacy target-less pair from before the layout was keyed by target is
    migrated into its own target dir on first sight, so an existing dataset keeps
    its (expensive) alignments instead of re-running them."""
    layout.resolve_aligned_json(cfg.aligned_root, _ep_rel(cfg.cei_root, ep),
                                _episode_inner(cfg.cei_root, ep), cfg.target)
    return _aligned_qpos(cfg.aligned_root, cfg.cei_root, ep, cfg.target).is_file()
def _finalize_done(cfg, ep) -> bool:
    """Is this (target, episode) already in the deliverable tree?

    Finalize is a copy, not a computation, so it needs its own predicate: without one
    every restart re-copies every delivered episode, and -- worse -- there is no way
    to report how much of the deliverable tree is still outstanding."""
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    if not ep_json.is_file():
        return False
    dst = cfg.final_root / cfg.target / ep / ep_json.parent.name
    if not (dst / f"{ep_json.parent.name}.json").is_file():
        return False
    # every camera whose composite exists upstream must have been copied
    for cam in cfg.cameras:
        if cam == "wrist":
            continue
        src = (_render_out_dir(cfg.render_root, cfg.cei_root, ep, cfg.target, cam)
               / "composite_over_inpainted.mp4")
        if src.is_file() and not (dst / f"{cam}.mp4").is_file():
            return False
    return True


def _render_done(cfg, ep, cam):
    return (_render_out_dir(cfg.render_root, cfg.cei_root, ep, cfg.target, cam)
            / "composite_over_inpainted.mp4").is_file()


# ────────────────────────────────────────────────────────────────────
# Prep phase — dataset-level artifacts, blocking, once
# ────────────────────────────────────────────────────────────────────

async def prep_phase(cfg: PipelineConfig, episodes: list[str], stages: dict,
                     worker: Optional["WorkerPool | PersistentWorker"],
                     node: NodeContext, *,
                     seed_extrinsics: bool = True) -> tuple[bool, dict[str, str]]:
    """Run the dataset-level artifacts the per-episode loop depends on.

    Returns ``(ok, failed)`` — ``failed`` maps each episode whose ``droid2cei``
    produced no CEI JSON to the reason. Those episodes are excluded from the rest
    of the run: every later stage reads that JSON, so keeping them would just
    turn one conversion failure into a failure in each downstream stage.

    ``episodes`` is already this node's *shard*. The extrinsic fit is a single
    dataset-wide artifact, so in a multi-node run only the **primary** node
    (rank 0) fits it; every other node converts its own shard and then blocks on
    a filesystem barrier until the primary's ``extrinsic.json`` appears.

      1. ``droid2cei``  — convert every raw episode to CEI format. Dispatched
         **per episode, concurrently** (gated by the droid2cei semaphore) so the
         conversion prologue is parallel instead of one serial pass.
      2. For each camera, ``sam3`` on a seed episode, then ``fit_cei`` — the
         per-camera extrinsic (shared across episodes; the rig is fixed).

    ``align_dataset`` is *not* run here anymore — it is now a per-episode stage
    inside the streaming phase, so rendering can start as soon as an episode's
    own alignment (+ masks + inpaint) is ready instead of waiting for the whole
    dataset to align.

    In **stage-major** order the seeding half (2) is *not* run here: it moves into
    the extrinsic phase, which by then already has every episode's masks, so no
    seed-only ``sam3`` run is needed at all. Pass ``seed_extrinsics=False``.
    """
    ok, failed = await prep_convert(cfg, episodes, stages)
    if not ok:
        return False, failed
    # Everything after this point must see only the episodes that CONVERTED.
    episodes = [ep for ep in episodes if ep not in failed]
    # Extrinsic seeding is gone: poses are per-episode, estimated from DROID's own
    # stored extrinsic, so there is no shared artifact to bootstrap (or, in a
    # multi-node run, to wait for). `seed_extrinsics` is accepted for API
    # compatibility and ignored.
    return True, failed


_ERR_RE = re.compile(
    r"(?:ValueError|RuntimeError|OSError|IOError|KeyError|IndexError|TypeError|"
    r"AssertionError|MemoryError|CalledProcessError|Exception)\s*:\s*(.+)")


def _failure_reason(log_root: Path, stage: str, tag: str, limit: int = 220) -> str:
    """Why a stage failed, read back from its log — for labelling the episode.

    The child writes its traceback to ``<stage>__<tag>.log``, so the exception
    line is both the most specific and the most useful thing to show: on DROID the
    common one is the timestamp-alignment threshold, which is a property of the
    recording, not of this run.
    """
    path = log_root / f"{stage}__{tag}.log"
    try:
        lines = [ln.strip() for ln in
                 path.read_text(errors="replace").splitlines() if ln.strip()]
    except Exception:
        return "no log"
    # droid2cei --continue_on_error swallows the exception and prints
    #   [FAIL] <src> -> <dst>: <message>
    # Episode dirs contain colons (Mon_Jun_19_00:04:09_2023) but never ": ", so
    # colon-space separates the message cleanly.
    for line in reversed(lines[-80:]):
        if line.startswith("[FAIL]"):
            rest = line[len("[FAIL]"):].strip()
            if " -> " in rest:
                rest = rest.split(" -> ", 1)[1]
            if ": " in rest:
                rest = rest.split(": ", 1)[1]
            return rest[:limit]
    for line in reversed(lines[-80:]):
        m = _ERR_RE.search(line)
        if m:
            return m.group(1)[:limit]
    return (lines[-1][:limit] if lines else "no output")


def record_failed_episodes(cfg: PipelineConfig, failed: dict[str, str],
                           recovered: Iterable[str] = (),
                           stage: str = "droid2cei") -> Optional[Path]:
    """Write/refresh ``<cei_root>/failed_episodes.json``.

    A durable label for episodes the conversion could not produce, so it is
    obvious later WHY the dataset has fewer episodes than the raw tree. It is a
    record, not a blacklist: a later run re-attempts them (you may have raised
    ``--max_time_delta_ms``) and an episode that converts is removed from here.
    """
    path = Path(cfg.cei_root) / "failed_episodes.json"
    blob: dict = {"format": "cei_failed_episodes", "episodes": {}}
    if path.is_file():
        try:
            old = json.loads(path.read_text())
            if isinstance(old.get("episodes"), dict):
                blob["episodes"] = old["episodes"]
        except Exception:
            pass
    for ep in recovered:
        blob["episodes"].pop(ep, None)
    settings = (conversion_settings(cfg) if stage == "droid2cei"
                else {"max_episode_frames": cfg.max_episode_frames})
    for ep, reason in failed.items():
        blob["episodes"][ep] = {"stage": stage, "reason": reason,
                                "params": settings,
                                "when": time.strftime("%Y-%m-%d %H:%M:%S")}
    blob["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
    if not blob["episodes"] and not path.is_file():
        return None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(blob, indent=2) + "\n")
    except OSError as exc:
        print(f"[prep] could not write {path}: {exc}", file=sys.stderr)
        return None
    return path


# The droid2cei settings that decide whether an episode converts. A recorded
# failure is only trusted while these are unchanged: raising --max_time_delta_ms
# is exactly how you un-fail a timestamp-misaligned recording, so the label has
# to expire by itself when you do.
_CONVERSION_KEYS = ("max_time_delta_ms", "fps", "output_width", "output_height")


def conversion_settings(cfg: PipelineConfig) -> dict:
    """The effective ``dataset.droid2cei`` settings, as the child will see them."""
    from spaces import config as _cfgmod

    try:
        # main() already exported the resolved file as $SPACES_CONFIG for every
        # child, so plain discovery here sees exactly what droid2cei will see.
        blob = _cfgmod.load_config(_cfgmod.find_config_path(None))
        sec = _cfgmod.section_for(blob, "dataset.droid2cei")
    except Exception:
        sec = {}
    return {k: sec.get(k) for k in _CONVERSION_KEYS}


def load_failed_records(cfg: PipelineConfig) -> dict[str, dict]:
    """episode -> the full recorded failure (reason, stage, params, when)."""
    path = Path(cfg.cei_root) / "failed_episodes.json"
    if not path.is_file():
        return {}
    try:
        blob = json.loads(path.read_text())
    except Exception:
        return {}
    eps = blob.get("episodes") or {}
    return {ep: rec for ep, rec in eps.items() if isinstance(rec, dict)}


def load_failed_episodes(cfg: PipelineConfig) -> dict[str, str]:
    """episode -> reason, from ``<cei_root>/failed_episodes.json`` (may be empty)."""
    path = Path(cfg.cei_root) / "failed_episodes.json"
    if not path.is_file():
        return {}
    try:
        blob = json.loads(path.read_text())
    except Exception:
        return {}
    return {ep: str((rec or {}).get("reason") or "unknown")
            for ep, rec in (blob.get("episodes") or {}).items()}


def _reconcile_failed(cfg: PipelineConfig, episodes: Iterable[str],
                      failed: dict[str, str]) -> Optional[Path]:
    """Refresh the on-disk label: add what failed, drop what now converts."""
    return record_failed_episodes(
        cfg, failed, recovered=[ep for ep in episodes if _cei_done(cfg, ep)])


async def prep_convert(cfg: PipelineConfig, episodes: list[str],
                       stages: dict) -> tuple[bool, dict[str, str]]:
    """``droid2cei`` for every raw episode — dispatched per episode, concurrently
    (gated by the droid2cei semaphore) so the conversion prologue is parallel
    instead of one serial pass. This is stage 1 in every execution order.

    On resume, episodes already recorded as unconvertible are **not retried**:
    the failure is a property of the recording, so re-reading a 250 MB episode to
    fail the same way costs time and says nothing new. The label expires by itself
    when the settings that decide the outcome change (``--max_time_delta_ms`` and
    friends), and ``--retry_failed_episodes`` forces an attempt regardless.
    """
    settings = conversion_settings(cfg)
    recorded = load_failed_records(cfg)
    skipped: dict[str, str] = {}
    stale: list[str] = []
    for ep in episodes:
        rec = recorded.get(ep)
        if rec is None or _cei_done(cfg, ep):
            continue
        if rec.get("stage") != "droid2cei":
            continue      # e.g. a length exclusion: not a conversion verdict
        if cfg.retry_failed_episodes:
            continue
        if rec.get("params") == settings:
            skipped[ep] = str(rec.get("reason") or "recorded failure")
        else:
            stale.append(ep)
    if stale:
        old = recorded[stale[0]].get("params")
        why = ("the record predates settings tracking"
               if not isinstance(old, dict) or not old
               else f"settings changed: {old} -> {settings}")
        print(f"[prep] droid2cei: retrying {len(stale)} recorded failure(s) — {why}",
              flush=True)
    if skipped:
        print(f"[prep] droid2cei: SKIPPING {len(skipped)} episode(s) recorded as "
              f"failed under these settings (not retried; "
              f"--retry_failed_episodes forces it):", flush=True)
        for ep, why in skipped.items():
            print(f"[prep]   {ep}: {why}", flush=True)
            if cfg._dash_state is not None:
                cfg._dash_state.stage_event("droid2cei", ep, "FAIL(recorded)",
                                            detail=why)

    missing = [ep for ep in episodes if not _cei_done(cfg, ep) and ep not in skipped]
    if missing:
        print(f"[prep] droid2cei: converting {len(missing)}/{len(episodes)} episode(s) "
              f"(parallel, limit={cfg.limits.get('droid2cei', 1)})", flush=True)

        async def _convert(ep: str) -> int:
            return await stages["droid2cei"].run(ep, cmd_droid2cei_episode(cfg, ep))

        await asyncio.gather(*[_convert(ep) for ep in missing])
        still_missing = [ep for ep in episodes if not _cei_done(cfg, ep)]
        if still_missing:
            # Don't abort the whole run for a few bad episodes: on DROID the usual
            # cause is a recording whose camera/action timestamps cannot be aligned
            # within --max_time_delta_ms, which no amount of retrying fixes. Label
            # them and take them OUT of the run — every later stage needs the CEI
            # JSON, so leaving them in only produces a cascade of failures.
            failed = {ep: _failure_reason(stages["droid2cei"].log_root, "droid2cei", ep)
                      for ep in still_missing}
            print(f"[prep] droid2cei FAILED for {len(still_missing)} episode(s) — "
                  f"marked failed and excluded from every downstream stage:",
                  file=sys.stderr, flush=True)
            for ep in still_missing:
                print(f"[prep]   {ep}: {failed[ep]}", file=sys.stderr, flush=True)
                if cfg._dash_state is not None:
                    cfg._dash_state.stage_event("droid2cei", ep, "FAIL(no CEI JSON)",
                                                detail=failed[ep])
            path = _reconcile_failed(cfg, episodes, failed)
            if path is not None:
                print(f"[prep] recorded -> {path}", file=sys.stderr, flush=True)
            failed = {**skipped, **failed}
            if len(failed) >= len(episodes):
                return False, failed
            return True, failed
    elif skipped:
        print(f"[prep] droid2cei: nothing to convert "
              f"({len(episodes) - len(skipped)} ready, {len(skipped)} failed)",
              flush=True)
    else:
        print("[prep] droid2cei: skipped (all episodes converted)", flush=True)
    # Nothing failed now, so clear any label left by an earlier run: raising
    # --max_time_delta_ms (or fixing the recording) is meant to un-fail an episode.
    _reconcile_failed(cfg, episodes, {})
    return True, dict(skipped)




# ────────────────────────────────────────────────────────────────────
# Per-episode streaming task — SAM3 -> ProPainter -> render + composite
# ────────────────────────────────────────────────────────────────────

async def episode_prepare(cfg: PipelineConfig, ep: str, stages: dict,
                          worker: Optional["WorkerPool | PersistentWorker"] = None):
    """Prepare wave for one episode — everything a render needs, EXCEPT the
    render itself. Runs, concurrently:

      * per camera:  ``sam3 -> propainter``  (masks + inpainted background), and
      * ``align``    (this episode's target-embodiment qpos),

    then the per-camera **extrinsic estimation** (``ensure``): copy a
    well-estimated pooled extrinsic for this episode, or fit a fresh one if the
    camera is unestimated. Doing the estimation in the prepare wave — which the
    orchestrator completes for *all* episodes before starting the render wave —
    guarantees the camera-extrinsic estimation stage runs before rendering, and
    front-loads any warm-start GUI interaction.

    Returns ``(cam_ok, align_ok)`` for the render wave.

    With ``--persistent_workers`` the (sam3 -> propainter) pair is served by one
    resident fused worker (both models stay loaded; masks handed over in memory).
    """
    async def cam_chain(camera):
        # A fused job that failed leaves a possibly PARTIAL mask dir, which
        # _mask_done (any *.png) would call finished — so the retry has to ignore it.
        redo_mask = False
        if _worker_usable(worker, cfg, f"{ep}[{camera}]"):
            if _mask_done(cfg, ep, camera) and _inpaint_done(cfg, ep, camera):
                return True
            rc = await worker.submit(f"{ep}[{camera}]",
                                     _fused_payload(cfg, ep, camera, inpaint=True))
            if rc == 0 and _mask_done(cfg, ep, camera):
                if not _inpaint_done(cfg, ep, camera):
                    print(f"[stream] {ep}[{camera}]: inpaint missing (composite will fall back)",
                          file=sys.stderr)
                return True
            # The fused job failed. Retry ONCE down the subprocess path before
            # giving up on this camera: that is a genuinely different environment
            # (a fresh process, and SAM3 without ProPainter also resident, so a
            # lower peak), which is enough to get past a transient OOM. If it is
            # the data that is bad, the retry fails too and we skip as before.
            print(f"[stream] {ep}[{camera}]: fused job failed (rc={rc}) — retrying "
                  f"as separate sam3 + propainter subprocesses", file=sys.stderr)
            redo_mask = True
            if not worker.alive:
                _worker_usable(worker, cfg, f"{ep}[{camera}]")
        # default (and fallback): two subprocesses (sam3 then propainter)
        if redo_mask or not _mask_done(cfg, ep, camera):
            rc = await stages["sam3"].run(f"{ep}[{camera}]", cmd_sam3(cfg, ep, camera))
            if rc != 0 or not _mask_done(cfg, ep, camera):
                print(f"[stream] SKIP {ep}[{camera}] downstream: sam3 failed", file=sys.stderr)
                return False
        if not _inpaint_done(cfg, ep, camera):
            rc = await stages["propainter"].run(
                f"{ep}[{camera}]", cmd_propainter(cfg, ep, camera),
                env={"SPACES_PROPAINTER_CONCURRENCY": str(cfg.limits.get("propainter", 1))})
            if rc != 0 or not _inpaint_done(cfg, ep, camera):
                print(f"[stream] {ep}[{camera}]: propainter failed (composite will fall back)",
                      file=sys.stderr)
        return True

    async def align_chain():
        if _align_done_ep(cfg, ep):
            return True
        rc = await stages["align"].run(f"{ep}", cmd_align(cfg, ep))
        if rc != 0 or not _align_done_ep(cfg, ep):
            print(f"[stream] SKIP render {ep}: align failed", file=sys.stderr)
            return False
        return True

    # Masks/inpaint (per camera) and alignment are independent → run together.
    cam_ok, align_ok = await asyncio.gather(
        asyncio.gather(*[cam_chain(c) for c in cfg.cameras]),
        align_chain(),
    )

    # Extrinsic ESTIMATION runs here, in the prepare wave — BEFORE any rendering
    # — for every ext camera whose masks are ready: copy a well-estimated pooled
    # extrinsic, or fit a fresh one (adaptive: a cheap auto finetune for small
    # drift, or the warm-start GUI for a moved camera). Because the orchestrator
    # finishes every episode's prepare wave before starting the render wave, all
    # extrinsics are estimated (and all warm-start GUI picks done) before render.
    if cfg.ensure_extrinsics and align_ok:
        for camera, ok in zip(cfg.cameras, cam_ok):
            if (not ok or camera == "wrist" or _render_done(cfg, ep, camera)
                    or _extrinsic_step_done(cfg, ep, camera)):
                continue
            rc = await stages["extrinsic"].run(f"{ep}[{camera}]",
                                               cmd_ensure_extrinsic(cfg, ep, camera))
            if rc != 0:
                print(f"[stream] {ep}[{camera}]: extrinsic ensure failed "
                      f"(render will fall back to the shared extrinsic)", file=sys.stderr)
    return list(cam_ok), bool(align_ok)


async def run_stage_major(cfg: PipelineConfig, episodes: list[str], stages: dict,
                          worker: Optional["WorkerPool | PersistentWorker"],
                          node: NodeContext,
                          start_render_worker=None) -> None:
    """STAGE-MAJOR (breadth-first) execution: each stage runs to completion over
    the WHOLE dataset before the next stage begins.

        1. droid2cei   all episodes      (done by prep_convert before we get here)
        2. sam3        all (episode, camera)
        3. propainter  all (episode, camera)
        4. align       all episodes
        5. extrinsic   seed, then all (episode, camera)
        6. render      all (episode, camera), then finalize

    Contrast the per-episode ``stream`` order, where a single episode walks the
    whole chain and stages overlap across episodes. Stage-major trades that
    overlap (so the GPU idles through CPU-bound phases and the wall time is
    typically longer) for a dataset-wide barrier between stages, which is what
    you want when you intend to inspect every stage's output before paying for
    the next one, and it groups all warm-start GUI picks into one sitting.

    ``align`` is not in the requested list but the renderer cannot run without
    it, so it gets its own full-dataset pass between propainter and extrinsic —
    leaving the order of the named stages exactly as asked.

    Within a phase every item is dispatched at once and gated only by that
    stage's semaphore, so a phase is as parallel as its ``--limit_*`` allows.
    Failures are per item: a camera whose sam3 failed is dropped from the later
    phases, the rest of the dataset continues.
    """
    ext_cams = [c for c in cfg.cameras if c != "wrist"]
    pairs = [(ep, cam) for ep in episodes for cam in cfg.cameras]
    mask_ok: dict[tuple[str, str], bool] = {}
    align_ok: dict[str, bool] = {}

    def _phase(n: int, name: str, todo: int, total: int) -> None:
        print(f"\n[stream] ── phase {n}/6 · {name} — {todo} to do / {total} total "
              f"(limit={cfg.limits.get(name, 1)})", flush=True)

    # ── 2. sam3 over the whole dataset ──────────────────────────────
    todo = select_todo(pairs, lambda p: _mask_done(cfg, *p))
    _phase(2, "sam3", len(todo), len(pairs))

    async def _sam3(ep: str, cam: str) -> bool:
        # A resident fused worker still helps here (SAM3 loads once); the
        # mask->inpaint fusion cannot apply because propainter is a later phase.
        if _worker_usable(worker, cfg, f"{ep}[{cam}]"):
            rc = await worker.submit(f"{ep}[{cam}]",
                                     _fused_payload(cfg, ep, cam, inpaint=False))
            if rc == 0 and _mask_done(cfg, ep, cam):
                return True
            # Retry once as a subprocess (fresh process, lower peak) before
            # dropping this camera — see cam_chain for the reasoning.
            print(f"[stream] {ep}[{cam}]: fused job failed (rc={rc}) — retrying as a "
                  f"sam3 subprocess", file=sys.stderr)
            if not worker.alive:
                _worker_usable(worker, cfg, f"{ep}[{cam}]")
        rc = await stages["sam3"].run(f"{ep}[{cam}]", cmd_sam3(cfg, ep, cam))
        if rc != 0 or not _mask_done(cfg, ep, cam):
            print(f"[stream] SKIP {ep}[{cam}] downstream: sam3 failed", file=sys.stderr)
            return False
        return True

    res = await asyncio.gather(*[_sam3(ep, c) for ep, c in todo], return_exceptions=True)
    for (ep, c), r in zip(todo, res):
        if isinstance(r, BaseException):
            print(f"[stream] sam3 {ep}[{c}] raised: {r!r}", file=sys.stderr)
        mask_ok[(ep, c)] = (r is True)
    _rest = [p for p in pairs if p not in mask_ok]
    for p, done in zip(_rest, probe_many(_rest, lambda p: _mask_done(cfg, *p))):
        mask_ok[p] = done

    # ── 3. propainter over the whole dataset ────────────────────────
    todo = [p for p in select_todo(pairs, lambda p: _inpaint_done(cfg, *p))
            if mask_ok[p]]
    todo, _undecodable = _drop_undecodable(cfg, todo)
    _phase(3, "propainter", len(todo), len(pairs))

    async def _inpaint(ep: str, cam: str) -> None:
        rc = await stages["propainter"].run(
            f"{ep}[{cam}]", cmd_propainter(cfg, ep, cam),
            env={"SPACES_PROPAINTER_CONCURRENCY": str(cfg.limits.get("propainter", 1))})
        if rc != 0 or not _inpaint_done(cfg, ep, cam):
            # Non-fatal: the composite step falls back when there is no background.
            print(f"[stream] {ep}[{cam}]: propainter failed (composite will fall back)",
                  file=sys.stderr)

    res = await asyncio.gather(*[_inpaint(ep, c) for ep, c in todo], return_exceptions=True)
    for (ep, c), r in zip(todo, res):
        if isinstance(r, BaseException):
            print(f"[stream] propainter {ep}[{c}] raised: {r!r}", file=sys.stderr)

    # ── 4. extrinsic estimation over the whole dataset ──────────────
    # Runs BEFORE align: this is the one phase that can block on a human (the
    # warm-start pick, then the approve/discard review), so it is done while the
    # long unattended alignment still lies ahead rather than after it. It needs
    # the masks and the CEI JSON, never the retargeted trajectory.
    #
    # Every episode gets its own pose, estimated from DROID's stored extrinsic. No
    # seed to bootstrap: seeding existed only to give the pool a first member.
    _ext_pairs = [p for p in pairs if p[1] in ext_cams and mask_ok[p]]
    todo = [p for p in select_todo(_ext_pairs, lambda p: _extrinsic_step_done(cfg, *p))
            if not _render_done(cfg, *p)]
    _phase(4, "extrinsic", len(todo), len(episodes) * len(ext_cams))

    async def _ext(ep: str, cam: str) -> None:
        rc = await stages["extrinsic"].run(f"{ep}[{cam}]",
                                           cmd_ensure_extrinsic(cfg, ep, cam))
        if rc != 0:
            print(f"[stream] {ep}[{cam}]: extrinsic estimation failed — this episode "
                  f"cannot be rendered for {cam}", file=sys.stderr)

    res = await asyncio.gather(*[_ext(ep, c) for ep, c in todo],
                               return_exceptions=True)
    for (ep, c), r in zip(todo, res):
        if isinstance(r, BaseException):
            print(f"[stream] extrinsic {ep}[{c}] raised: {r!r}", file=sys.stderr)


    # ── 5. align over the whole dataset, for EVERY target ───────────
    # Masks, the inpainted background and the extrinsic are properties of the
    # recording and are already done; only the retargeted trajectory is a property
    # of the target robot, so this is the first phase that multiplies by target.
    targets = list(cfg.targets or (cfg.target,))
    todo_pairs = select_todo([(t, ep) for t in targets for ep in episodes],
                             lambda te: _align_done_ep(replace(cfg, target=te[0]), te[1]))
    _phase(5, "align", len(todo_pairs), len(episodes) * len(targets))
    if len(targets) > 1:
        print(f"[stream]   targets: {' '.join(targets)}", flush=True)

    async def _align(t: str, ep: str) -> bool:
        tcfg = replace(cfg, target=t)
        tag = ep if len(targets) == 1 else f"{ep}<{t}>"
        rc = await stages["align"].run(tag, cmd_align(tcfg, ep))
        if rc != 0 or not _align_done_ep(tcfg, ep):
            print(f"[stream] SKIP render {tag}: align failed", file=sys.stderr)
            return False
        return True

    res = await asyncio.gather(*[_align(t, ep) for t, ep in todo_pairs],
                              return_exceptions=True)
    for (t, ep), r in zip(todo_pairs, res):
        if isinstance(r, BaseException):
            print(f"[stream] align {ep}<{t}> raised: {r!r}", file=sys.stderr)
        align_ok[(t, ep)] = (r is True)
    _rest = [(t, ep) for t in targets for ep in episodes if (t, ep) not in align_ok]
    for te, done in zip(_rest, probe_many(
            _rest, lambda te: _align_done_ep(replace(cfg, target=te[0]), te[1]))):
        align_ok[te] = done

    # ── 6. render over the whole dataset, for EVERY target, then finalize ──
    # The extrinsic is shared, so a second target re-renders through the SAME
    # camera pose with a different robot -- which is the point of the split roots
    # (renders/<target>_<cam>/, aligned/<target>/, <final_root>/<target>/).
    # Deliver whatever is ALREADY renderable before starting the render phase. This
    # used to happen only after every render finished, which meant a pod killed
    # mid-phase -- routine here, since the platform kills for low GPU utilisation --
    # never delivered the backlog from earlier sessions, however much of it was
    # sitting complete on the shared volume. Doing it first costs seconds and makes
    # each restart immediately useful.
    _fin_cand = [(t, ep) for t in targets for ep in episodes if align_ok[(t, ep)]]
    _fin_todo = select_todo(_fin_cand,
                            lambda te: _finalize_done(replace(cfg, target=te[0]), te[1]))
    if _fin_todo:
        print(f"[stream] finalize backlog: delivering {len(_fin_todo)} of "
              f"{len(_fin_cand)} (target, episode) pair(s) already rendered",
              flush=True)
        _fr = await asyncio.gather(
            *[asyncio.to_thread(_finalize_episode, replace(cfg, target=t), ep)
              for t, ep in _fin_todo], return_exceptions=True)
        _bad = [(te, r) for te, r in zip(_fin_todo, _fr) if isinstance(r, BaseException)]
        for (t, ep), r in _bad[:10]:
            print(f"[stream] finalize {ep}<{t}> raised: {r!r}", file=sys.stderr)
        if _bad:
            print(f"[stream] finalize: {len(_bad)} pair(s) failed to deliver",
                  file=sys.stderr)

    _cand = [(t, ep, c) for t in targets for ep, c in pairs
             if c in ext_cams and align_ok[(t, ep)] and mask_ok[(ep, c)]]
    todo = select_todo(_cand, lambda x: _render_done(replace(cfg, target=x[0]), x[1], x[2]))
    _phase(6, "render", len(todo), len(episodes) * len(ext_cams) * len(targets))
    # Resident RoboGS worker(s) start HERE, not up front: rendering is the last
    # phase, so loading them earlier would hold VRAM idle through phases 2-5.
    #
    # But a resident worker is built for ONE case (case=cfg.target at start-up) and
    # the job payload carries no case, so with several targets every render would be
    # rasterised from whichever embodiment's Gaussians happen to be loaded --
    # silently the wrong robot. Model-load time is not worth that, so with more than
    # one target we render as per-episode subprocesses, which take --target per
    # invocation.
    if todo and start_render_worker is not None:
        # One resident worker set PER TARGET (each with its own queue dir), so a
        # multi-embodiment run still loads every model once instead of per render.
        await start_render_worker()

    async def _render(t: str, ep: str, cams: list[str]) -> None:
        # Route to THIS target's resident worker (or to a subprocess when that
        # target has none): the queue dir is per case, so a job can never be
        # claimed by a worker holding another embodiment's Gaussians.
        tcfg = replace(cfg, target=t,
                       robogs_jobs_dir=(cfg.robogs_jobs_dirs or {}).get(t))
        label = "+".join(cams)
        tag = f"{ep}[{label}]" if len(targets) == 1 else f"{ep}[{label}]<{t}>"
        # Every camera of this episode goes in ONE job so the per-frame deform is
        # paid once for the pair. Each still gets its own extrinsic: the pose is
        # per (episode, camera) and a shared one would misproject the other view.
        ext = ({c: _render_ext_json(tcfg, ep, c) for c in cams} if len(cams) > 1
               else _render_ext_json(tcfg, ep, cams[0]))
        # Tell the render how many peers it has, so it can size its ffmpeg/OpenCV
        # thread budget instead of each job assuming it owns every core. Without
        # this, N concurrent renders each spawn an ffmpeg that wants all cores:
        # measured on 20-CPU/8-GPU nodes, 64 renders tripled per-job latency.
        await stages["render"].run(
            tag, cmd_render(tcfg, ep, cams, ext),
            env={"SPACES_RENDER_CONCURRENCY": str(cfg.limits.get("render", 1))})

    # Finalize each (target, episode) AS SOON AS its own cameras are rendered, not
    # in one sweep after the whole phase. The deliverable tree is the only output
    # anyone consumes, and batching it at the end meant a node that died late --
    # which is routine here, since the platform kills pods for low GPU utilisation --
    # wrote NOTHING, despite having every artifact on the shared volume. Observed
    # exactly that: of 8 pods, 7 were Terminated and only the survivor finalized, so
    # <final_root> held 1/8 of the episodes while the intermediate tree held nearly
    # all of them. Grouping does not change concurrency: every group is dispatched
    # at once and the render stage semaphore still bounds what actually runs.
    groups: dict[tuple[str, str], list[str]] = {}
    for t, ep, c in todo:
        groups.setdefault((t, ep), []).append(c)
    if todo:
        _multi = sum(1 for cams in groups.values() if len(cams) > 1)
        print(f"[stream] render: {len(todo)} (episode,camera) item(s) in {len(groups)} job(s) "
              f"— {_multi} of them render several cameras in one pass, which pays the "
              f"per-frame deform (53% of a render) once instead of per camera", flush=True)

    async def _render_and_finalize(t: str, ep: str, cams: list[str]) -> None:
        try:
            await _render(t, ep, cams)
        except BaseException as exc:  # noqa: BLE001 - one episode must not stop the phase
            print(f"[stream] render {ep}[{'+'.join(cams)}]<{t}> raised: {exc!r}",
                  file=sys.stderr)
        # Finalize even when a camera failed: _finalize_episode copies what exists
        # and says what is missing, so a partial episode is still delivered.
        await asyncio.to_thread(_finalize_episode, replace(cfg, target=t), ep)

    # Dispatch through a BOUNDED POOL of workers pulling from an iterator, rather than
    # creating one task per group up front. Two reasons, the first a hard bug:
    #
    #  * Each task's PROLOGUE runs synchronously in the event-loop thread before its
    #    first await — `_render_ext_json` does a `Path.is_file()` on the shared mount per
    #    camera, and `cmd_render` builds paths. Creating every task at once therefore ran
    #    ~2 mount stats x len(groups) back-to-back in ONE ready-queue pass: 99,632 stats
    #    for batch4's ten targets. Callbacks scheduled DURING that pass (a finished
    #    render's `proc.wait()` completion, posted by the child watcher thread) only run
    #    in the NEXT iteration, so the loop could not observe any render finishing for
    #    hours. Observed exactly that: one wave of `--limit_render` renders completed and
    #    delivered its composites, no `[render] OK` was ever printed, the stage semaphore
    #    was never released and the phase dispatched nothing further — a hard stall that
    #    scales with (episodes x targets), which is why smaller batches never showed it.
    #  * 49,816 live tasks is a lot of memory for no benefit.
    #
    # The stage semaphore still bounds what RUNS; this bounds what is PREPARED, and the
    # pool keeps every render slot fed because a worker takes the next group as soon as
    # its own finishes. Order within the phase is irrelevant — every group is independent
    # and idempotent.
    _groups = iter(groups.items())
    _take = asyncio.Lock()

    async def _render_worker() -> None:
        while True:
            async with _take:
                try:
                    (t, ep), cams = next(_groups)
                except StopIteration:
                    return
            await _render_and_finalize(t, ep, cams)

    _n_workers = max(1, min(len(groups), 4 * max(1, int(cfg.limits.get("render", 1) or 1))))
    if todo:
        print(f"[stream] render: dispatching via {_n_workers} worker(s) "
              f"(prepared-ahead bound; the render semaphore still caps concurrency)",
              flush=True)
    await asyncio.gather(*[_render_worker() for _ in range(_n_workers)],
                         return_exceptions=True)

    # Backstop sweep: anything still undelivered after the render phase (a pair whose
    # composite appeared late, or a copy that failed above). The backlog sweep before
    # rendering already handled the common case, so this is normally a no-op.
    _late = [(t, ep) for t in targets for ep in episodes
             if align_ok[(t, ep)] and not _finalize_done(replace(cfg, target=t), ep)]
    if _late:
        _lr = await asyncio.gather(
            *[asyncio.to_thread(_finalize_episode, replace(cfg, target=t), ep)
              for t, ep in _late], return_exceptions=True)
        _bad = [(te, r) for te, r in zip(_late, _lr) if isinstance(r, BaseException)]
        for (t, ep), r in _bad[:10]:
            print(f"[stream] finalize {ep}<{t}> raised: {r!r}", file=sys.stderr)
        print(f"[stream] finalize: delivered {len(_late) - len(_bad)} late pair(s)"
              + (f", {len(_bad)} failed" if _bad else ""), flush=True)


async def episode_pipeline(cfg: PipelineConfig, ep: str, stages: dict,
                           worker: Optional["WorkerPool | PersistentWorker"]) -> None:
    """One episode's FULL stream: ``(sam3 -> propainter) ‖ align -> extrinsic -> render``.

    This is the streaming (default) shape: every episode is an independent chain, so
    while episode A renders, episode B inpaints and episode C segments — all stages
    overlap, gated only by their per-stage semaphores. Contrast ``--wave_barrier``,
    which finishes EVERY episode's prepare before ANY render (needed only when a
    refit can block on the warm-start GUI, since you don't want half the dataset
    rendered with a pose that is about to be re-fitted).

    Per-episode streaming is safe because each episode renders with the extrinsic
    that ITS OWN ensure step assigned in ``extrinsic_map.json``.
    """
    cam_ok, align_ok = await episode_prepare(cfg, ep, stages, worker)
    await episode_render(cfg, ep, stages, cam_ok, align_ok)


async def episode_render(cfg: PipelineConfig, ep: str, stages: dict,
                         cam_ok: list, align_ok: bool):
    """Render wave for one episode — RoboGS render + composite per ext camera
    (using the extrinsic assigned during the prepare wave's estimation stage),
    then finalize. The orchestrator only starts the render wave after EVERY
    episode's prepare wave (incl. extrinsic estimation) has finished, so the
    camera-extrinsic estimation stage always precedes rendering."""
    if not align_ok:
        return  # render needs the aligned qpos
    cams: list[str] = []
    for camera, ok in zip(cfg.cameras, cam_ok):
        if not ok:
            continue
        if camera == "wrist":  # wrist extrinsic is per-frame; renderer needs a fixed cam
            continue
        if _render_done(cfg, ep, camera):
            print(f"[stream] SKIP render {ep}[{camera}] (already done)")
            continue
        cams.append(camera)
    if cams:
        # ONE job for every camera still to do: the views share the per-frame MuJoCo
        # FK + Gaussian deformation (53% of a render), while each keeps this
        # episode's OWN pose for its camera, then the dataset-level assignment.
        ext = ({c: _render_ext_json(cfg, ep, c) for c in cams} if len(cams) > 1
               else _render_ext_json(cfg, ep, cams[0]))
        await stages["render"].run(f"{ep}[{'+'.join(cams)}]",
                                   cmd_render(cfg, ep, cams, ext))

    # ── Finalize (blocking file copies) — off the event loop so it doesn't
    # stall other episodes' stages.
    await asyncio.to_thread(_finalize_episode, cfg, ep)


def _finalize_episode(cfg: PipelineConfig, ep: str) -> None:
    """Copy each camera's composite mp4 (renamed to ``<camera>.mp4``) + the
    aligned episode JSON into ``<final_root>/<target>/<outer>/<inner>/``.

    Resulting shape matches ``droid_cei``::

        <final_root>/<target>/<ep>/<inner>/<inner>.json
        <final_root>/<target>/<ep>/<inner>/ext1.mp4
        <final_root>/<target>/<ep>/<inner>/ext2.mp4
    """
    ep_json = _cei_episode_json_for(cfg.cei_root, ep)
    if not ep_json.is_file():
        return
    inner = ep_json.parent.name
    dst_dir = cfg.final_root / cfg.target / ep / inner
    dst_dir.mkdir(parents=True, exist_ok=True)

    # Aligned episode JSON (per-frame target-embodiment qpos).
    aligned_npy = _aligned_qpos(cfg.aligned_root, cfg.cei_root, ep, cfg.target)
    src_json = aligned_npy.with_suffix("").with_suffix(".json")
    if src_json.is_file():
        shutil.copy2(src_json, dst_dir / f"{inner}.json")

    # Composite mp4 per camera.
    for camera in cfg.cameras:
        if camera == "wrist":
            continue
        composite = _render_out_dir(cfg.render_root, cfg.cei_root, ep, cfg.target, camera) / "composite_over_inpainted.mp4"
        if composite.is_file():
            shutil.copy2(composite, dst_dir / f"{camera}.mp4")
        else:
            print(f"[finalize] {ep}[{camera}]: composite mp4 not found ({composite})",
                  file=sys.stderr)
    print(f"[finalize] {ep} -> {dst_dir}", flush=True)


# ────────────────────────────────────────────────────────────────────
# Orchestrator
# ────────────────────────────────────────────────────────────────────

def _rank_barrier_dir(cfg: "PipelineConfig") -> Path:
    """Where ranks publish "I finished", on the SHARED filesystem.

    Keyed by ``SPACES_RUN_ID`` for the same reason the launcher keys its rank-election dir
    that way: markers from a previous run would satisfy the barrier instantly, so a
    resubmit would exit early and reproduce the truncation this prevents. The launcher
    already requires a fresh id per submission, so this adds no new obligation.

    Under the intermediate root rather than a log dir because each rank creates its own
    timestamped log dir (``20260904_200237`` vs ``...239``), so log dirs are per-rank and
    cannot be a rendezvous.
    """
    run_id = os.environ.get("SPACES_RUN_ID") or "default"
    return Path(cfg.intermediate_root) / "_rank_barrier" / run_id


async def run_pipeline(cfg: PipelineConfig, episodes: list[str]):
    log_root = cfg.intermediate_root / "_pipeline_logs" / time.strftime("%Y%m%d_%H%M%S")
    log_root.mkdir(parents=True, exist_ok=True)
    print(f"[stream] {len(episodes)} episode(s); logs -> {log_root}", flush=True)

    # GPU pool shared by every GPU-bound stage (pins CUDA_VISIBLE_DEVICES per job).
    scheduler = GpuScheduler(cfg.gpus, cfg.jobs_per_gpu)
    print(f"[stream] {scheduler.describe()}", flush=True)
    print(f"[stream] {cfg.node.describe()}", flush=True)

    dash_state = getattr(cfg, "_dash_state", None)
    gpu_stages = set(scheduling.GPU_STAGES)
    if cfg.extrinsic_warm_start != "gui":
        gpu_stages.add("extrinsic")      # a droid-warm-start fit is GPU work
    else:
        print("[stream] extrinsic stays off the GPU pool and at limit 1: "
              "--extrinsic_warm_start gui blocks for a human on one port",
              flush=True)
    stages = {
        n: Stage(n, asyncio.Semaphore(cfg.limits.get(n, 1)), log_root,
                 gpu=(scheduler if n in gpu_stages else None),
                 dash=dash_state)
        for n in ("droid2cei", "sam3", "propainter", "fit_cei", "extrinsic", "align", "render")
    }

    # Optional persistent fused worker(s): SAM3 + ProPainter stay resident. With
    # multiple GPUs we spawn one worker per GPU (each pinned) and round-robin
    # jobs across them; with 0/1 GPU it is a single worker (unchanged behaviour).
    worker: Optional[WorkerPool] = None
    robogs_workers: dict = {}          # target -> _RoboGSResidentWorker
    robogs_jobs_dirs: dict = {}        # target -> queue dir (passed per render job)
    if cfg.persistent_workers:
        tokens = scheduler.tokens or [None]
        multi = len(tokens) > 1
        pool_workers = []
        for i, tok in enumerate(tokens):
            env = {"CUDA_VISIBLE_DEVICES": tok} if tok is not None else {}
            # Cap CPU threads per worker: with one worker per GPU (plus the render
            # workers) every torch process would otherwise spin up intra-op threads
            # for ALL cores and thrash. Split the cores across the workers.
            if len(tokens) > 1:
                per = max(1, (os.cpu_count() or 8) // (2 * len(tokens)))
                env.update({"OMP_NUM_THREADS": str(per), "MKL_NUM_THREADS": str(per),
                            "OPENBLAS_NUM_THREADS": str(per)})
            name = f"fused{i}" if multi else "fused"
            pool_workers.append(PersistentWorker(name, _fused_worker_cmd(cfg), log_root,
                                                 env=(env or None)))
        worker = WorkerPool(pool_workers)
        await worker.start()
        # The models take a while to load, but a worker that is going to die at
        # import dies within a second or two. Check early so the run reports it
        # here rather than at the first job, and drop straight to the plain
        # sam3 -> propainter path (identical outputs, just slower).
        await asyncio.sleep(3.0)
        if not worker.alive:
            note = worker.death_note()
            print("[stream] the resident fused worker exited during start-up; "
                  "continuing WITHOUT it (separate sam3 + propainter subprocesses).",
                  file=sys.stderr, flush=True)
            if note:
                print(f"[stream] last lines of the worker log:\n{note}",
                      file=sys.stderr, flush=True)
            if dash_state is not None:
                dash_state.note("fused worker failed to start — using separate "
                                "sam3 + propainter subprocesses", stage="sam3")
            with contextlib.suppress(Exception):
                await worker.stop()
            worker = None
            cfg._worker_dead_reported = True

    try:
        # Graceful shutdown: on Ctrl-C / `kill` (SIGINT/SIGTERM) cancel this task
        # so the in-flight stage subprocesses are terminated (Stage.run) and the
        # fused worker is stopped (finally) — no orphaned GPU/GUI processes.
        _loop = asyncio.get_running_loop()
        _main_task = asyncio.current_task()

        def _request_shutdown(signame: str):
            print(f"\n[stream] {signame} received — shutting down: terminating running "
                  f"stages and freeing GPU/GUI...", file=sys.stderr, flush=True)
            if _main_task is not None:
                _main_task.cancel()

        for _sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError, ValueError):
                _loop.add_signal_handler(_sig, _request_shutdown, _sig.name)

        # ── Prep phase: dataset-level artifacts (blocking) ───────
        # In stage-major order the extrinsic seeding is NOT done here: it belongs
        # to phase 5, by which time every episode already has masks.
        ok, failed_eps = await prep_phase(cfg, episodes, stages, worker, cfg.node,
                                          seed_extrinsics=(cfg.order != "stage"))
        if not ok:
            print("[stream] prep failed; aborting.", file=sys.stderr)
            return
        if failed_eps:
            # Drop them for good: every downstream stage needs the CEI JSON.
            episodes = [ep for ep in episodes if ep not in failed_eps]
            print(f"[stream] {len(failed_eps)} episode(s) marked FAILED at droid2cei "
                  f"and excluded; {len(episodes)} episode(s) continue", flush=True)
            if cfg._dash_state is not None:
                cfg._dash_state.set_failed_episodes(failed_eps)
            if not episodes:
                print("[stream] no episodes left to process.", file=sys.stderr)
                return

        # Built HERE, after conversion: it reads the CEI JSONs, which only exist once
        # droid2cei has run. _mask_done needs it to tell a complete mask directory from
        # one an interrupted SAM3 left behind, and falls back to the old existence test
        # while it is absent -- so a failure here degrades rather than blocks.
        build_cei_frame_counts(cfg, episodes)

        # ── Streaming phase: two waves so the extrinsic ESTIMATION stage always
        # completes before rendering ──────────────────────────────────────────
        # Wave 1 (per episode, concurrent): masks + inpaint + align + extrinsic
        # estimation.  Wave 2 (per episode): render + composite + finalize. The
        # split guarantees every episode's camera extrinsic is estimated (incl.
        # any warm-start GUI picks) before ANY rendering starts.
        # ── Execution phase ─────────────────────────────────────────────────
        # Resident RoboGS render worker(s): one per GPU, sharing a self-balancing
        # job queue. In stream/wave order they start UP FRONT because a render can
        # begin as soon as the first episode is prepared. In stage-major order
        # rendering is the LAST phase, so starting them here would pin ~4 GB of
        # VRAM per GPU idle through sam3/propainter/extrinsic (and could OOM
        # them) — there they are started on demand, just before phase 6.
        async def _start_robogs_worker() -> None:
            """Start a resident worker set PER TARGET, so no model is reloaded and no
            job can be claimed by a worker holding the wrong embodiment."""
            if not cfg.persistent_workers:
                return
            for t in (cfg.targets or (cfg.target,)):
                if t in robogs_workers:
                    continue
                w = _RoboGSResidentWorker(cfg, log_root,
                                          tokens=(scheduler.tokens or [None]), case=t)
                if await w.start():
                    robogs_workers[t] = w
                    robogs_jobs_dirs[t] = str(w.jobs_dir)
                else:
                    print(f"[robogs-worker] <{t}> unavailable; that target renders as "
                          f"per-episode subprocesses", file=sys.stderr, flush=True)
            # Single-target runs keep the old contract: cfg carries the queue dir.
            if len(robogs_jobs_dirs) == 1 and len(cfg.targets or (cfg.target,)) == 1:
                cfg.robogs_jobs_dir = next(iter(robogs_jobs_dirs.values()))
            cfg.robogs_jobs_dirs = dict(robogs_jobs_dirs)

        if cfg.order != "stage":
            await _start_robogs_worker()

        if cfg.order == "stage":
            # STAGE-MAJOR (default): every stage runs to completion over the whole
            # dataset before the next one starts.
            print(f"[stream] stage-major over {len(episodes)} episode(s): "
                  f"droid2cei -> sam3 -> propainter -> extrinsic -> align -> render "
                  f"(each stage finishes the WHOLE dataset before the next begins)",
                  flush=True)
            await run_stage_major(cfg, episodes, stages, worker, cfg.node,
                                  start_render_worker=_start_robogs_worker)
        elif cfg.order == "stream":
            # True streaming. Every episode is an independent chain
            # (sam3 -> propainter) ‖ align -> extrinsic -> render, so all stages
            # overlap across episodes instead of the render pool idling through a
            # dataset-wide prepare phase.
            print(f"[stream] streaming {len(episodes)} episode(s): per-episode "
                  f"sam3 -> propainter -> align -> extrinsic -> render (all stages overlap)",
                  flush=True)
            results = await asyncio.gather(
                *[episode_pipeline(cfg, ep, stages, worker) for ep in episodes],
                return_exceptions=True,
            )
            for ep, r in zip(episodes, results):
                if isinstance(r, Exception):
                    print(f"[stream] episode failed {ep}: {r!r}", file=sys.stderr)
        else:
            # Two waves: finish EVERY episode's prepare before ANY render. Needed
            # when a refit can block on the warm-start GUI (adaptive/warmstart_gui),
            # so no episode renders with a pose that is about to be re-fitted.
            prep = await asyncio.gather(
                *[episode_prepare(cfg, ep, stages, worker) for ep in episodes],
                return_exceptions=True,
            )
            ready = []
            for ep, r in zip(episodes, prep):
                if isinstance(r, Exception):
                    print(f"[stream] prepare failed for {ep}: {r!r}", file=sys.stderr)
                    ready.append(([False] * len(cfg.cameras), False))
                else:
                    ready.append(r)
            print(f"[stream] extrinsic estimation + prepare done; starting render wave "
                  f"({len(episodes)} episodes)", flush=True)
            await asyncio.gather(*[
                episode_render(cfg, ep, stages, cam_ok, align_ok)
                for ep, (cam_ok, align_ok) in zip(episodes, ready)
            ])
        print(f"[stream] done ({len(episodes)} episodes). Logs in {log_root}", flush=True)
        # Do not exit while peers are still rendering. A rank that exits 0 early is read
        # by the job scheduler as the run having finished: measured on an 8-node run, two
        # ranks finished, the job was marked succeed, and six pods were Terminated
        # mid-render, losing 951 composites while reporting success.
        if cfg.node.is_distributed:
            await asyncio.to_thread(
                rank_exit_barrier, _rank_barrier_dir(cfg), cfg.node,
                timeout=cfg.rank_exit_timeout,
                log=lambda m: print(m, flush=True))
    finally:
        if worker is not None:
            await worker.stop()
        for _t, _w in list(robogs_workers.items()):
            await _w.stop()


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="End-to-end streaming pipeline (DROID -> composited target render).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--input_dir", default="data/droid")
    p.add_argument("--cei_root", default=None,
                   help="Source CEI dataset (produced by spaces.dataset.droid2cei). "
                        "Default: <input_dir>_cei, i.e. beside --input_dir.")
    p.add_argument("--intermediate_root", default=None,
                   help="Root of the episode-first intermediate tree. Each episode gets its own "
                        "<intermediate_root>/<ep>/<inner>/ subdir containing masks/, inpainted/, "
                        "renders/, and the aligned <inner>.json + .qpos.npy. "
                        "Default: <input_dir>_cei_intermediate.")
    p.add_argument("--final_root", default=None,
                   help="Final per-(target, episode) results — the composite mp4s + a copy "
                        "of the target-aligned episode JSON, in the same shape as droid_cei/. "
                        "Default: <input_dir>_cei_final.")
    p.add_argument("--mask_root", default=None,
                   help="Override intermediate_root for SAM3 masks only (still episode-first).")
    p.add_argument("--inpainted_root", default=None,
                   help="Override intermediate_root for ProPainter outputs only.")
    p.add_argument("--aligned_root", default=None,
                   help="Override intermediate_root for the CEI-aligned qpos/JSON only.")
    p.add_argument("--render_root", default=None,
                   help="Override intermediate_root for RoboGS renders + composite only.")
    p.add_argument("--source", default="franka_robotiq")
    p.add_argument("--target", default="franka_leap")
    p.add_argument("--cameras", nargs="+", default=["ext1", "ext2"],
                   choices=["ext1", "ext2", "wrist"])
    p.add_argument("--sam3_checkpoint",
                   default=str(Path.home() / ".cache/modelscope/hub/models/facebook/sam3/sam3.pt"))
    p.add_argument("--sam3_prompt", default="robotic arm")
    p.add_argument("--sam3_det_thresh", type=float, default=0.6,
                   help="SAM3 detection gate for the merged multi-frame passes "
                        "(lower recovers more arm parts but risks background; <=0 keeps "
                        "the built-in ~0.7 gate). See spaces.masking.obtain_mask.")
    p.add_argument("--sam3_keep_top_k", type=int, default=0,
                   help="Keep only the top-K highest-scoring objects per frame when "
                        "merging SAM3 detections (0 = merge all).")
    p.add_argument("--sam3_prompt_frames", type=int, default=3,
                   help="Number of evenly-spaced frames to re-detect + merge the prompt "
                        "at (one SAM3 session each; fixes arm drop-out as it moves). "
                        "Time scales ~linearly with this.")
    # Per-camera overrides. Primarily set via the YAML config as a mapping, e.g.
    #   pipeline.stream: {sam3_det_thresh_by_camera: {wrist: 0.5}}
    # On the CLI, pass "camera=value" tokens.
    p.add_argument("--sam3_det_thresh_by_camera", nargs="*", default=None,
                   help="Per-camera override of --sam3_det_thresh (YAML {cam: val} or CLI 'cam=val').")
    p.add_argument("--sam3_keep_top_k_by_camera", nargs="*", default=None,
                   help="Per-camera override of --sam3_keep_top_k.")
    p.add_argument("--sam3_prompt_frames_by_camera", nargs="*", default=None,
                   help="Per-camera override of --sam3_prompt_frames.")
    p.add_argument("--fallback_fx", type=float, default=None)
    p.add_argument("--fallback_fy", type=float, default=None)
    p.add_argument("--fallback_cx", type=float, default=None)
    p.add_argument("--fallback_cy", type=float, default=None)
    p.add_argument("--fallback_hfov_deg", type=float, default=87.0,
                   help="Horizontal FoV (deg) to derive fit_cei fallback fx (ext cams). Default 87 (RealSense D435).")
    p.add_argument("--fallback_vfov_deg", type=float, default=58.0,
                   help="Vertical FoV (deg) to derive fit_cei fallback fy. Default 58 (RealSense D435).")
    p.add_argument("--python", default=sys.executable,
                   help="Interpreter used for every stage. Defaults to whichever Python "
                        "is running the orchestrator (so activating your env is enough); "
                        "override only if you want a different env for the stages.")
    p.add_argument("--robogs_python", default=None,
                   help="Override interpreter for the child gsplat 4drender.py subprocess. "
                        "Defaults to --python. Set this only if you keep gsplat in a separate env.")
    p.add_argument("--robogs_root", default=None,
                   help="RoboGS checkout for the render stage (default: <repo>/thirdparty/robogs). "
                        "Used by the resident RoboGS render worker and the render subprocess.")
    p.add_argument("--limit_droid2cei", type=int, default=4)
    p.add_argument("--limit_sam3", type=int, default=None,
                   help="Max concurrent SAM3 jobs. Default (None): adaptive — the GPU "
                        "pool capacity (len(gpus) * jobs_per_gpu), so multi-GPU is used "
                        "with no tuning; 1 on a single GPU.")
    p.add_argument("--limit_propainter", type=int, default=None,
                   help="Max concurrent ProPainter jobs (adaptive to GPU capacity by default).")
    p.add_argument("--limit_fit_cei", type=int, default=None,
                   help="Max concurrent fit_cei jobs (adaptive to GPU capacity by default).")
    p.add_argument("--limit_align", type=int, default=None,
                   help="Max concurrent align jobs (adaptive to GPU capacity by default).")
    p.add_argument("--limit_render", type=int, default=None,
                   help="Max concurrent RoboGS render jobs (adaptive to GPU capacity by default).")
    p.add_argument("--limit_extrinsic", type=int, default=None,
                   help="Max concurrent per-episode extrinsic jobs. Default: the GPU "
                        "pool capacity, like the other GPU stages -- a fit is ~1 GB of "
                        "VRAM and ~10 s, and each job writes its own per-episode pose, "
                        "so there is nothing to serialise. Forced to 1 under "
                        "--extrinsic_warm_start gui, which blocks for a human on one port.")
    # ── Streaming reuse-aware extrinsic estimation (per-episode, pre-render) ──
    p.add_argument("--targets", nargs="+", default=None,
                   help="Align and render for EVERY listed target embodiment in one "
                        "run (default: just --target). Masks, the inpainted background "
                        "and the camera extrinsic are properties of the recording and "
                        "are computed once; only align and render multiply by target, "
                        "since aligned/<target>/, renders/<target>_<cam>/ and "
                        "<final_root>/<target>/ are already keyed by it.")
    p.add_argument("--resume_matrix_max", type=int, default=200,
                   help="Print the per-episode resume matrix only when the dataset has "
                        "at most this many episodes. Each row costs ~8 filesystem "
                        "round-trips, which on a remote mount is minutes of startup for "
                        "a table that is unreadable at 5k rows. The phase plan always "
                        "prints; --dashboard_only shows the full matrix.")
    p.add_argument("--max_episode_frames", type=int, default=4000,
                   help="Exclude episodes longer than this many frames (0 = no cap). "
                        "SAM3 and ProPainter hold the whole clip in VRAM -- measured "
                        "5.5 GiB + 7.4 MiB/frame for SAM3, ~16 MiB/frame for ProPainter "
                        "-- so a very long episode OOMs mid-stage instead of running "
                        "slowly. Excluded episodes are recorded and reported, not retried.")
    p.add_argument("--retry_failed_episodes", action="store_true",
                   help="Re-attempt episodes recorded in "
                        "<cei_root>/failed_episodes.json as unconvertible. By "
                        "default a resume SKIPS them (the failure is a property of "
                        "the recording), and the record expires by itself when the "
                        "conversion settings that decide it change.")
    p.add_argument("--no_ensure_extrinsics", dest="ensure_extrinsics", action="store_false",
                   help="Disable the per-episode extrinsic-ensure step; render always uses "
                        "the shared <camera>_ext_param/extrinsic.json (classic fixed-rig).")
    p.set_defaults(ensure_extrinsics=True)
    p.add_argument("--extrinsic_warm_start", choices=["droid", "gui"], default="droid",
                   help="Warm start for a FRESH extrinsic fit. 'droid' (DEFAULT) seeds "
                        "from DROID's own stored <cam>_cam_extrinsics and refines it with "
                        "a coarse+fine CMA-ES pass, so the extrinsic stage never blocks "
                        "and a whole-dataset run is unattended. 'gui' opens the browser "
                        "picker and BLOCKS until a human saves a pose. Verify an overlay "
                        "before trusting 'droid' on an unfamiliar rig.")
    p.add_argument("--gui_host", default="0.0.0.0",
                   help="Host for the warm-start GUI.")
    p.add_argument("--gui_port", type=int, default=8000,
                   help="Port for the warm-start GUI.")
    # ── Adaptive execution: GPU pool + multi-node episode sharding ──────────
    p.add_argument("--gpus", nargs="*", default=None,
                   help="Physical GPU tokens (ordinals like '0 1 2 3', or UUIDs) to schedule "
                        "the GPU stages over; each stage subprocess is pinned to one via "
                        "CUDA_VISIBLE_DEVICES. Default: auto-detect from CUDA_VISIBLE_DEVICES, "
                        "else `nvidia-smi`. Pass nothing / no GPU -> stages inherit the "
                        "ambient environment (single-GPU / CPU).")
    p.add_argument("--jobs_per_gpu", type=int, default=1,
                   help="How many GPU jobs may share one GPU. Total GPU concurrency = "
                        "len(gpus) * jobs_per_gpu; raise it to pack more small jobs per card.")
    p.add_argument("--num_nodes", type=int, default=None,
                   help="Number of cooperating nodes; episodes are split into disjoint strided "
                        "shards (episodes[node_rank::num_nodes]) against the shared filesystem. "
                        "Default: auto-detect (SPACES_NUM_NODES / Slurm SLURM_NNODES / OpenMPI), else 1.")
    p.add_argument("--node_rank", type=int, default=None,
                   help="This node's 0-based rank in [0, num_nodes). Default: auto-detect "
                        "(SPACES_NODE_RANK / SLURM_NODEID / OMPI_COMM_WORLD_RANK), else 0.")
    p.add_argument("--rank_exit_timeout", type=float, default=86400.0,
                   help="In a multi-node run, how long a rank that has finished its own "
                        "shard waits for the other ranks before exiting anyway. It waits "
                        "at all because a rank exiting 0 early makes the job scheduler "
                        "treat the whole run as complete and terminate the pods that are "
                        "still rendering. Default 24h: a render phase can legitimately "
                        "run for hours, and expiring early would reintroduce the bug.")
    p.add_argument("--node_barrier_timeout", type=float, default=7200.0,
                   help="Seconds a non-primary node waits for the primary's shared extrinsic "
                        "fit before aborting.")
    p.add_argument("--episodes", nargs="*", default=None,
                   help="Override episode list (outer dirnames under --input_dir).")
    p.add_argument("--max_episodes", type=int, default=0,
                   help="Cap the number of episodes (0=all).")
    p.add_argument("--persistent_workers", action="store_true",
                   help="Keep SAM3 + ProPainter resident in one long-lived fused worker "
                        "(spaces.pipeline.fused_worker) instead of reloading them per "
                        "(episode, camera). The worker segments then inpaints in a single "
                        "process with the masks handed over in memory (no PNG round-trip). "
                        "Models stay serialised (one job at a time); RoboGS render is "
                        "unaffected (separate nested subprocess).")
    p.add_argument("--sam3_compile", action="store_true",
                   help="torch.compile the SAM3 backbone. Only takes effect WITH "
                        "--persistent_workers (applied to the resident fused worker so the "
                        "~350 s one-time compile warmup amortizes across episodes; ~1.24x "
                        "steady-state on an RTX 4090). Ignored for the per-episode subprocess "
                        "path, where it would re-warm every episode. Needs a linkable "
                        "libcuda.so (else add CUDA .../lib/stubs to LIBRARY_PATH).")
    p.add_argument("--propainter_max_decode_frames", type=int, default=2000,
                   help="Skip inpainting a clip longer than this (0 = no limit). "
                        "ProPainter reads the whole video into one in-memory tensor "
                        "and dies inside libswscale ('Failed initializing scaling "
                        "graph') well below --max_episode_frames, which is sized for "
                        "SAM3 and chunks. Such pairs fail identically on every retry, "
                        "so they are skipped once with a note and the composite falls "
                        "back. 1-frame clips are always skipped.")
    p.add_argument("--propainter_resize_ratio", type=float, default=1.0,
                   help="Inpaint at this fraction of the source resolution then upsample the "
                        "result back to full res (both the fused-worker engine and the "
                        "subprocess path restore full res). 0.5 = ~3.5x faster ProPainter "
                        "with a small foreground-sharpness tradeoff; 1.0 = full res.")
    p.add_argument("--sam3_temporal_stride", type=int, default=1,
                   help="Segment only every N-th frame with SAM3 (prompts spread over the "
                        "subset) then nearest-upsample masks to all frames — ~Nx faster while "
                        "keeping the multi-prompt (n_prompt_frames) robustness. 3 pairs well "
                        "with sam3_prompt_frames=3 (measured ~0.91 mask IoU / ~97% arm coverage "
                        "vs full k=3). 1 = every frame.")
    p.add_argument("--order", choices=["stage", "stream", "wave"], default="stage",
                   help="Execution order across the DAG. "
                        "'stage' (DEFAULT) = STAGE-MAJOR: each stage finishes the WHOLE "
                        "dataset before the next starts — droid2cei -> sam3 -> propainter "
                        "-> extrinsic -> align -> render. Easiest to inspect stage by "
                        "stage and it groups every warm-start GUI pick into one sitting, "
                        "but stages cannot overlap so the GPU idles through CPU-bound "
                        "phases and total wall time is usually longer. "
                        "'stream' = per-episode chains; all stages overlap across "
                        "episodes (fastest). "
                        "'wave' = finish every episode's prepare, then every render.")
    p.add_argument("--wave_barrier", action="store_true",
                   help="Deprecated alias for --order wave: finish every episode's prepare "
                        "(masks+inpaint+align+extrinsic) before ANY render.")
    # ── live web dashboard (progress + the human-in-the-loop PnP station) ──
    p.add_argument("--dashboard", action=argparse.BooleanOptionalAction, default=True,
                   help="Serve the live dashboard: run progress plus the warm-start "
                        "picker. Extrinsic estimation needs a hand-picked pose, so a long "
                        "run WILL stop and ask; the dashboard is where it asks. One page, "
                        "one port (tunnel-friendly), and the next request replaces the "
                        "previous one automatically. --no-dashboard falls back to a "
                        "standalone GUI per request.")
    p.add_argument("--dashboard_only", action="store_true",
                   help="Serve the dashboard and run NOTHING: the resume matrix and "
                        "the artefact previews only. The view is rebuilt from disk, so "
                        "it tracks a run in progress elsewhere (e.g. on a cluster) "
                        "against the same roots. Nothing is written and no GPU is used.")
    p.add_argument("--dashboard_port", type=int, default=8100,
                   help="Dashboard port (the next free one is used if taken).")
    p.add_argument("--dashboard_host", default="0.0.0.0")
    p.add_argument("--dashboard_open", action=argparse.BooleanOptionalAction, default=True,
                   help="Open the dashboard in a browser when the run starts.")
    p.add_argument("--dry_run", action="store_true",
                   help="List the DAG that would be executed, then exit.")
    apply_config(p, "pipeline.stream")
    return p.parse_args()


def _propagate_config(args) -> Optional[str]:
    """Make the run's YAML config visible to every stage subprocess.

    Each stage resolves its own settings from the config, but it is a separate
    process: without this, ``--config my_run.yaml`` would apply to the
    orchestrator only and the stages would silently fall back to the shipped
    ``configs/spaces.yaml``. Exporting ``$SPACES_CONFIG`` (which sits above the
    file-name search in the discovery order) makes one file govern the whole run.
    """
    from spaces import config as _cfgmod

    path = _cfgmod.find_config_path(getattr(args, "config", None))
    if path is None:
        return None
    os.environ["SPACES_CONFIG"] = str(path)
    return str(path)


def main() -> int:
    args = _parse_args()
    # Output roots live BESIDE the input dir by default: for --input_dir <p>/<name>
    # they are <p>/<name>_cei, <p>/<name>_cei_intermediate and <p>/<name>_cei_final.
    # For the documented layout (data/droid) that is exactly data/droid_cei etc., so
    # nothing changes there — but pointing --input_dir at another disk now takes its
    # outputs along instead of writing into ./data relative to the cwd.
    input_dir = Path(args.input_dir).expanduser().resolve()

    def _root(explicit, suffix: str) -> Path:
        if explicit:
            return Path(explicit).expanduser().resolve()
        return input_dir.with_name(input_dir.name + suffix)

    cei_root = _root(args.cei_root, "_cei")
    intermediate_root = _root(args.intermediate_root, "_cei_intermediate")
    final_root = _root(args.final_root, "_cei_final")
    # Episode-first layout: every per-episode artifact (masks, inpainted,
    # aligned qpos/json, renders) lives under <intermediate_root>/<ep>/<inner>/.
    # The four --*_root overrides let you spread a single stage's outputs onto
    # a different disk while keeping the episode-first structure.
    mask_root = Path(args.mask_root).resolve() if args.mask_root else intermediate_root
    inpainted_root = Path(args.inpainted_root).resolve() if args.inpainted_root else intermediate_root
    aligned_root = Path(args.aligned_root).resolve() if args.aligned_root else intermediate_root
    render_root = Path(args.render_root).resolve() if args.render_root else intermediate_root

    print(f"[stream] input  {input_dir}", flush=True)
    print(f"[stream] output {cei_root.name}/ {intermediate_root.name}/ "
          f"{final_root.name}/  under {cei_root.parent}", flush=True)

    # ── Adaptive execution: resolve node shard context + GPU pool ───────────
    cfg_path = _propagate_config(args)
    if cfg_path:
        print(f"[stream] config: {cfg_path} (propagated to every stage via "
              f"$SPACES_CONFIG)", flush=True)
    node = scheduling.detect_node_context(args.node_rank, args.num_nodes)
    gpus = scheduling.detect_gpu_tokens(args.gpus)
    jobs_per_gpu = max(1, args.jobs_per_gpu)
    capacity = len(gpus) * jobs_per_gpu
    # GPU-bound stage limits default to the GPU pool capacity (adaptive); an
    # explicit --limit_<stage> / config value always wins. droid2cei is CPU.
    limits = {
        "droid2cei": args.limit_droid2cei,
        "sam3": scheduling.adaptive_limit(args.limit_sam3, capacity),
        "propainter": scheduling.adaptive_limit(args.limit_propainter, capacity),
        "fit_cei": scheduling.adaptive_limit(args.limit_fit_cei, capacity),
        # Adaptive like the other GPU stages. It used to be pinned to 1 because the
        # warm-start GUI blocks for a human and binds a fixed port -- true only for
        # --extrinsic_warm_start gui, which is no longer the default, and the pool
        # that once serialised these jobs is gone (each writes its OWN per-episode
        # pose, so there is no shared state to contend for).
        "extrinsic": (1 if args.extrinsic_warm_start == "gui"
                      else scheduling.adaptive_limit(args.limit_extrinsic, capacity)),
        "align": scheduling.adaptive_limit(args.limit_align, capacity),
        "render": scheduling.adaptive_limit(args.limit_render, capacity),
    }

    cfg = PipelineConfig(
        input_dir=input_dir,
        cei_root=cei_root,
        intermediate_root=intermediate_root,
        final_root=final_root,
        mask_root=mask_root,
        inpainted_root=inpainted_root,
        aligned_root=aligned_root,
        render_root=render_root,
        # Per-episode extrinsics sit beside that episode's other stage artifacts.
        extrinsic_root=intermediate_root,
        source=args.source, target=args.target,
        cameras=list(args.cameras),
        sam3_checkpoint=Path(args.sam3_checkpoint),
        sam3_prompt=args.sam3_prompt,
        sam3_det_thresh=args.sam3_det_thresh,
        sam3_keep_top_k=args.sam3_keep_top_k,
        sam3_prompt_frames=args.sam3_prompt_frames,
        sam3_det_thresh_by_camera=parse_camera_overrides(args.sam3_det_thresh_by_camera, float),
        sam3_keep_top_k_by_camera=parse_camera_overrides(args.sam3_keep_top_k_by_camera, int),
        sam3_prompt_frames_by_camera=parse_camera_overrides(args.sam3_prompt_frames_by_camera, int),
        fallback_fx=args.fallback_fx, fallback_fy=args.fallback_fy,
        fallback_cx=args.fallback_cx, fallback_cy=args.fallback_cy,
        fallback_hfov_deg=args.fallback_hfov_deg, fallback_vfov_deg=args.fallback_vfov_deg,
        sam3_python=Path(args.python),
        robogs_python=Path(args.robogs_python) if args.robogs_python else Path(args.python),
        robogs_root=(Path(args.robogs_root).expanduser().resolve() if args.robogs_root
                     else Path(__file__).resolve().parents[3] / "thirdparty" / "robogs"),
        fit_seed_index=0,
        limits=limits,
        ensure_extrinsics=bool(args.ensure_extrinsics),
        extrinsic_warm_start=args.extrinsic_warm_start,
        gui_host=args.gui_host,
        gui_port=args.gui_port,
        dry_run=args.dry_run,
        persistent_workers=args.persistent_workers,
        sam3_compile=args.sam3_compile,
        propainter_resize_ratio=args.propainter_resize_ratio,
        propainter_max_decode_frames=args.propainter_max_decode_frames,
        sam3_temporal_stride=args.sam3_temporal_stride,
        wave_barrier=args.wave_barrier,
        retry_failed_episodes=args.retry_failed_episodes,
        max_episode_frames=int(args.max_episode_frames),
        resume_matrix_max=int(args.resume_matrix_max),
        targets=tuple(args.targets or (args.target,)),
        # --wave_barrier is the old spelling of --order wave; it only wins when
        # --order was left at its default, so an explicit --order always governs.
        order=("wave" if (args.wave_barrier and args.order == "stage") else args.order),
        dashboard=args.dashboard,
        dashboard_host=args.dashboard_host,
        dashboard_port=args.dashboard_port,
        dashboard_open=args.dashboard_open,
        gpus=gpus,
        jobs_per_gpu=jobs_per_gpu,
        node=node,
        node_barrier_timeout=args.node_barrier_timeout,
        rank_exit_timeout=args.rank_exit_timeout,
    )

    episodes = args.episodes if args.episodes else discover_raw_episodes(cfg.input_dir)
    if args.max_episodes:
        episodes = episodes[: args.max_episodes]
    if not episodes:
        print(f"[stream] no raw DROID episodes under {cfg.input_dir}")
        return 1

    # Length cap, applied BEFORE sharding so every node agrees on the dataset and
    # before droid2cei so no time is spent converting something that cannot run.
    episodes, too_long = filter_long_episodes(cfg, episodes)
    if too_long:
        print(f"[prep] {len(too_long)} episode(s) EXCLUDED as too long for SAM3/"
              f"ProPainter (--max_episode_frames {cfg.max_episode_frames}); "
              f"{len(episodes)} continue:", flush=True)
        for ep, why in sorted(too_long.items(), key=lambda kv: kv[0])[:10]:
            print(f"[prep]   {ep}: {why}")
        if len(too_long) > 10:
            print(f"[prep]   … and {len(too_long) - 10} more")
        record_failed_episodes(cfg, too_long, stage="length")
        print(f"[prep] recorded -> {Path(cfg.cei_root) / 'failed_episodes.json'}")
    if not episodes:
        print("[stream] every episode was excluded by --max_episode_frames; "
              "raise it or pass 0 to disable the cap", file=sys.stderr)
        return 1

    # Multi-node: keep only this node's disjoint strided shard of the dataset.
    total_episodes = len(episodes)
    episodes = cfg.node.shard(episodes)

    print(f"[stream] {scheduling.describe_gpus(cfg.gpus, cfg.jobs_per_gpu)}")
    print(f"[stream] {cfg.node.describe()}")
    print("[stream] limits: " + "  ".join(
        f"{k}={cfg.limits[k]}" for k in
        ("droid2cei", "sam3", "propainter", "fit_cei", "extrinsic", "align", "render")))
    if cfg.node.is_distributed:
        print(f"[stream] this node's shard: {len(episodes)}/{total_episodes} episode(s)")
        if not episodes:
            print(f"[stream] node {cfg.node.rank}: empty shard (nothing to do)")
            return 0

    if len(cfg.targets) > 1 and cfg.order != "stage":
        print(f"[stream] REFUSING TO RUN: --targets lists {len(cfg.targets)} embodiments, "
              f"but --order {cfg.order} processes only ONE target. Re-run with --order "
              f"stage to do all of them in one pass, or select a single target with "
              f"'--target X --targets X'.", file=sys.stderr)
        return 2

    known_failed = load_failed_episodes(cfg)
    # The per-episode listing costs ~8 filesystem round-trips per episode. On a
    # cross-region mount (~47 ms each) that is ~30 minutes for 5k episodes spent
    # printing a table nobody reads at that length -- and it is pure diagnostics.
    # So: probe it concurrently, and above --resume_matrix_max print the phase plan
    # only. The dashboard shows the same matrix, rebuilt from disk, on demand.
    if len(episodes) > cfg.resume_matrix_max:
        print(f"[stream] {len(episodes)} episode(s) — per-episode resume matrix "
              f"suppressed above --resume_matrix_max {cfg.resume_matrix_max} "
              f"(it costs ~8 stat()s each); the phase plan below carries the same "
              f"information, and --dashboard_only shows the matrix.", flush=True)
        _rows = []
    else:
        print(f"[stream] {len(episodes)} episode(s):")
        _rows = list(episodes)
    for i, ep in enumerate(_rows):
        if ep in known_failed and not _cei_done(cfg, ep):
            note = ("will be retried (--retry_failed_episodes)"
                    if cfg.retry_failed_episodes else "skipped on resume")
            print(f"  {i:3d}  {ep:40s}  [FAILED droid2cei, {note} — "
                  f"{known_failed[ep]}]")
            continue
        marks = [
            "cei" if _cei_done(cfg, ep) else "-",
            "align" if _align_done_ep(cfg, ep) else "-",
            *[f"mask/{c}" if _mask_done(cfg, ep, c) else "-" for c in cfg.cameras],
            *[f"inp/{c}"  if _inpaint_done(cfg, ep, c) else "-" for c in cfg.cameras],
            *[f"render/{c}" if _render_done(cfg, ep, c) else "-" for c in cfg.cameras],
        ]
        print(f"  {i:3d}  {ep:40s}  [{'  '.join(marks)}]")
    print("[stream] extrinsic: " + "  ".join(
        f"{c}={'done' if _extrinsic_done(cfg, c) else 'todo'}" for c in cfg.cameras))
    n_aligned = sum(1 for done in probe_many(episodes,
                                             lambda ep: _align_done_ep(cfg, ep)) if done)
    print(f"[stream] align:     {n_aligned}/{len(episodes)} episode(s) done  "
          f"(per-episode, streamed)")
    _ORDER_DESC = {
        "stage": "STAGE-MAJOR — each stage finishes the WHOLE dataset before the next",
        "stream": "streaming — per-episode chains, all stages overlap",
        "wave": "two waves — every prepare, then every render",
    }
    print(f"[stream] order:     {cfg.order}  ({_ORDER_DESC[cfg.order]})")
    if cfg.order == "stage":
        ext_cams = [c for c in cfg.cameras if c != "wrist"]
        _targets = list(cfg.targets or (cfg.target,))
        if len(_targets) > 1:
            print(f"[stream] targets:   {' '.join(_targets)}  "
                  f"(align + render run once per target; masks/inpaint/extrinsic are shared)")
        pairs = [(ep, c) for ep in episodes for c in cfg.cameras]
        ext_pairs = [(ep, c) for ep in episodes for c in ext_cams]
        # One cfg per target, hoisted out of the predicates below: `replace` on a
        # dataclass per item would otherwise run once per probe (~120k times with
        # six targets).
        cfg_by_t = {t: replace(cfg, target=t) for t in _targets}
        tgt_eps = [(t, ep) for t in _targets for ep in episodes]
        tgt_pairs = [(t, ep, c) for t in _targets for ep in episodes for c in ext_cams]
        # PROBE CONCURRENTLY. Every predicate here is one or more stat()s, and on a
        # cross-region mount a stat costs ~47 ms, so doing this serially made the
        # phase plan — which is only a printed summary — take HOURS before any GPU
        # work began. It is also the sweep that grows with --targets: phases 5 and 6
        # are len(episodes) x len(targets) and x len(cameras) too, so six targets on
        # a 10k-episode dataset is ~180k of the ~250k probes below.
        n_probes = (len(episodes) + 2 * len(pairs) + len(ext_pairs)
                    + len(tgt_eps) + len(tgt_pairs))
        if n_probes > 20_000:
            print(f"[stream] probing {n_probes} resume predicate(s) "
                  f"{max(1, int(os.environ.get('SPACES_PROBE_WORKERS', '48')))}-way "
                  f"to build the phase plan…", flush=True)

        def _count(items, done_pred):
            return sum(1 for done in probe_many(items, done_pred) if not done)

        todo = [
            ("1 droid2cei", _count(episodes, lambda ep: _cei_done(cfg, ep)),
             len(episodes)),
            ("2 sam3", _count(pairs, lambda p: _mask_done(cfg, *p)), len(pairs)),
            ("3 propainter", _count(pairs, lambda p: _inpaint_done(cfg, *p)), len(pairs)),
            ("4 extrinsic",
             _count(ext_pairs, lambda p: _render_done(cfg, *p)
                    or _extrinsic_step_done(cfg, *p)),
             len(ext_pairs)),
            ("5 align",
             _count(tgt_eps, lambda te: _align_done_ep(cfg_by_t[te[0]], te[1])),
             len(tgt_eps)),
            ("6 render",
             _count(tgt_pairs,
                    lambda tp: _render_done(cfg_by_t[tp[0]], tp[1], tp[2])),
             len(tgt_pairs)),
        ]
        for name, n, tot in todo:
            print(f"           phase {name:14s} {n:5d} to do / {tot} total")
    if cfg.persistent_workers:
        print("[stream] persistent_workers: ON (fused SAM3+ProPainter worker stays resident)")
        if cfg.order == "stage":
            print("[stream]   note: under --order stage the mask->inpaint fusion cannot "
                  "apply (a dataset-wide barrier separates them); SAM3 still loads once.")
    if args.dry_run:
        return 0

    for path in (cfg.cei_root, cfg.intermediate_root, cfg.final_root,
                 cfg.mask_root, cfg.inpainted_root, cfg.aligned_root, cfg.render_root):
        path.mkdir(parents=True, exist_ok=True)

    dash = None
    if cfg.dashboard:
        from spaces.pipeline.dashboard import Dashboard, DashboardState

        state = DashboardState({
            "target": cfg.target, "source": cfg.source,
            "cameras": list(cfg.cameras), "episodes": len(episodes),
            "episode_list": list(episodes),
            "input_dir": str(cfg.input_dir), "final_root": str(cfg.final_root),
            "node": cfg.node.describe(),
            # Roots the preview panel reads artefacts from (no copies, no
            # re-encoding — it serves the stage outputs where they already are).
            "cei_root": str(cfg.cei_root), "mask_root": str(cfg.mask_root),
            "inpainted_root": str(cfg.inpainted_root),
            "render_root": str(cfg.render_root),
            "aligned_root": str(cfg.aligned_root),
            "extrinsic_root": str(_extrinsic_root(cfg)),
        })
        dash = Dashboard(state, cfg.dashboard_host, cfg.dashboard_port)
        url = dash.start()
        cfg.dashboard_url = url.rstrip("/")
        cfg._dash_state = state
        print(f"[stream] dashboard: {url}", flush=True)
        if cfg.dashboard_host == "0.0.0.0":
            print(f"[stream] remote? tunnel one port: "
                  f"ssh -L {dash.port}:localhost:{dash.port} <user>@<server>", flush=True)
        print("[stream] warm-start picks will be requested there; the pipeline blocks "
              "until they are answered.", flush=True)
        if cfg.dashboard_open:
            import webbrowser
            with contextlib.suppress(Exception):
                webbrowser.open(url)

    rc = 0
    try:
        if args.dashboard_only:
            if dash is None:
                print("[stream] --dashboard_only needs the dashboard; drop "
                      "--no-dashboard", file=sys.stderr)
                return 2
            print("[stream] --dashboard_only: serving the resume matrix and the "
                  "artefact previews. NO stage will run; nothing is written.",
                  flush=True)
            view_only_watch(cfg, cfg._dash_state)
            print("[stream] the view refreshes from disk, so it tracks a run "
                  "happening elsewhere (e.g. on a cluster) against the same roots.",
                  flush=True)
        else:
            asyncio.run(run_pipeline(cfg, episodes))
    except BaseException as exc:
        rc = 1
        if dash is not None:
            cfg._dash_state.set_finished(1, f"{type(exc).__name__}: {exc}")
        raise
    finally:
        if dash is not None:
            if rc == 0 and not args.dashboard_only:
                cfg._dash_state.set_finished(0, "pipeline finished")
            print(f"[stream] dashboard still serving at {dash.url} "
                  f"(Ctrl-C to exit)", flush=True)
            try:
                while True:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                pass
            dash.stop()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
