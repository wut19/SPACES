"""Resident (persistent) RoboGS 4D-render worker.

A single long-lived process that pays the RoboGS startup cost ONCE — importing
torch / gsplat / mujoco / the diff-surfel rasterizer, initialising CUDA, and
constructing the ``Runner`` — then renders many episodes without re-paying any of
it (measured: ~13 s/episode resident vs ~22.5 s per cold subprocess).

STATIC per-target config (the semantic Gaussians ``.ply``, transform stats, the
robot semantic config / bind pose, the render frame) is set once at ``--serve``
start. Each JOB supplies the parts that vary per episode: the fitted fixed-camera
config, the episode's joint trajectory, and the output dir. ``Runner.eval`` reads
``self.cfg`` fresh and takes ``outpath`` as an argument, so the worker just mutates
the shared ``cfg`` and calls ``eval`` per job.

Two job transports:
  * ``--jobs_dir DIR`` (recommended for the orchestrator): a file queue. Clients
    drop ``<id>.req.json`` (written atomically); the worker renders and writes
    ``<id>.done`` = ``{"rc": ...}``. Multi-client, robust to torch's noisy stdout.
    Use :func:`submit_render_job` from the client side. A ``DIR/.ready`` file is
    touched once the Runner is built.
  * stdin (default): one JSON job per line, ``<done>`` file per job,
    ``{"cmd":"shutdown"}`` exits — same protocol as the fused SAM3+ProPainter worker.

Runs in the SPACES env (needs the RoboGS runtime). Uses the fixed-camera,
render-only path, so ``Runner.__init__`` loads no dataset.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def _load_robogs(robogs_root: Path):
    """Import RoboGS's ``Runner`` / ``Config`` / ``export_render_videos`` from the
    vendored ``robogs/4drender.py`` (module name starts with a digit -> load by path)."""
    # runner.py imports pycolmap at module scope; without it this worker exits during
    # startup and the orchestrator silently falls back to subprocess renders that fail
    # the same way. Repair before importing rather than after failing.
    from .robogs_runtime import ensure_pycolmap
    ensure_pycolmap()

    rr = Path(robogs_root).expanduser().resolve()
    pkg = rr / "robogs"
    if str(pkg) not in sys.path:
        sys.path.insert(0, str(pkg))
    spec = importlib.util.spec_from_file_location("robogs_4drender", pkg / "4drender.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return rr, mod


def _do_job(job: dict, runner, cfg, export_render_videos, ply: str, default_frame: str) -> int:
    """Render one episode job. Returns rc. Output/errors go to job['log']."""
    log_path = job.get("log") or os.devnull
    try:
        with open(log_path, "a") as logf, \
                contextlib.redirect_stdout(logf), contextlib.redirect_stderr(logf):
            out_dir = str(Path(job["output_dir"]).expanduser().resolve())
            cfg.render_camera_config = str(Path(job["render_camera_config"]).expanduser().resolve())
            cfg.render_views = job.get("render_views", "view1,view2")
            cfg.robot_joint_trajectory = str(Path(job["robot_joint_trajectory"]).expanduser().resolve())
            cfg.robot_joint_trajectory_index = int(job.get("robot_joint_trajectory_index", 0))
            if job.get("robot_initial_pose"):
                cfg.robot_initial_pose = str(Path(job["robot_initial_pose"]).expanduser().resolve())
            cfg.render_output_frame = job.get("render_output_frame", default_frame)
            runner.eval(step=0, ply_file=ply, outpath=out_dir)
            if job.get("export_video"):
                export_render_videos(render_dir=out_dir, output_dir=job.get("export_video_output_dir"),
                                     views=job.get("export_video_views", ""),
                                     fps=int(job.get("export_video_fps", 30)))
        return 0
    except Exception as exc:
        with contextlib.suppress(Exception):
            with open(log_path, "a") as logf:
                logf.write(f"[robogs-worker] job {job.get('tag')} failed: {exc}\n{traceback.format_exc()}\n")
        return 1


def _serve(args: argparse.Namespace) -> int:
    import torch  # noqa: F401  (CUDA init once, up front)

    rr, r4 = _load_robogs(args.robogs_root)
    os.chdir(str(rr))
    Config, Runner, export_render_videos = r4.Config, r4.Runner, r4.export_render_videos

    os.makedirs(args.init_output_dir, exist_ok=True)
    cfg = Config(
        semantic_ply_path=args.semantic_ply, semantic_transform_stats=args.semantic_stats,
        robot_semantic_config=args.semantic_config, robot_initial_pose=args.bind_pose,
        render_camera_source="fixed", render_output_frame=args.render_output_frame,
        output_dir=args.init_output_dir,
    )
    cfg.result_dir = args.init_output_dir
    runner = Runner(local_rank=0, world_rank=0, world_size=1, cfg=cfg)

    def run(job):
        return _do_job(job, runner, cfg, export_render_videos, args.semantic_ply, args.render_output_frame)

    if args.jobs_dir:
        jd = Path(args.jobs_dir).expanduser().resolve()
        jd.mkdir(parents=True, exist_ok=True)
        # Per-PID ready marker so a POOL of workers (one per GPU) sharing this
        # queue can each be awaited individually; ".ready" kept for compat.
        (jd / f".ready_{os.getpid()}").write_text("1")
        (jd / ".ready").write_text("1")
        print(f"[robogs-worker] resident Runner ready (pid={os.getpid()}); polling {jd}", flush=True)
        while True:
            reqs = sorted(jd.glob("*.req.json"))
            if not reqs:
                if (jd / ".shutdown").exists():
                    break
                time.sleep(0.15); continue
            for req in reqs:
                stem = req.name[:-len(".req.json")]
                proc = jd / f"{stem}.proc"
                try:
                    req.rename(proc)                     # atomically claim
                except OSError:
                    continue
                try:
                    job = json.loads(proc.read_text())
                except Exception:
                    (jd / f"{stem}.done").write_text(json.dumps({"rc": 1})); proc.unlink(missing_ok=True); continue
                rc = run(job)
                (jd / f"{stem}.done").write_text(json.dumps({"rc": rc}))
                proc.unlink(missing_ok=True)
        return 0

    # stdin transport
    print("[robogs-worker] resident Runner ready (stdin)", flush=True)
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
        rc = run(job)
        if job.get("done"):
            Path(job["done"]).write_text(json.dumps({"rc": rc}))
    with contextlib.suppress(Exception):
        import torch; torch.cuda.empty_cache()
    return 0


def submit_render_job(jobs_dir, payload: dict, *, tag: str = "render", timeout: float = 1800.0) -> int:
    """Client: drop a render job into a worker's ``--jobs_dir`` and wait for its rc.
    Writes ``<id>.req.json`` atomically (via a ``.tmp`` rename) and polls ``<id>.done``."""
    jd = Path(jobs_dir).expanduser().resolve()
    rid = f"{tag}_{uuid.uuid4().hex[:12]}"
    tmp = jd / f"{rid}.tmp"; req = jd / f"{rid}.req.json"; done = jd / f"{rid}.done"
    tmp.write_text(json.dumps({**payload, "tag": tag, "log": payload.get("log", str(jd / f"{rid}.log"))}))
    tmp.rename(req)
    t0 = time.time()
    while not done.exists():
        if time.time() - t0 > timeout:
            return 1
        time.sleep(0.2)
    try:
        rc = int(json.loads(done.read_text()).get("rc", 1))
    except Exception:
        rc = 1
    with contextlib.suppress(FileNotFoundError):
        done.unlink()
    return rc


def main() -> int:
    p = argparse.ArgumentParser(description="Resident RoboGS 4D-render worker (--serve).")
    p.add_argument("--serve", action="store_true", required=True)
    p.add_argument("--robogs_root", required=True)
    p.add_argument("--semantic_ply", required=True)
    p.add_argument("--semantic_stats", default=None)
    p.add_argument("--semantic_config", required=True)
    p.add_argument("--bind_pose", required=True)
    p.add_argument("--render_output_frame", default="robot", choices=["scene", "robot"])
    p.add_argument("--jobs_dir", default=None,
                   help="Poll this dir for <id>.req.json jobs (file-queue transport); "
                        "default: read jobs from stdin.")
    p.add_argument("--init_output_dir", default="/tmp/robogs_worker_init")
    return _serve(p.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
