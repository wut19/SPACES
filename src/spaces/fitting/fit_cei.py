#!/usr/bin/env python3
"""Run extrinsic estimation directly on CEI-DROID episodes.

**One mode: browser warm start + CMA-ES finetune.** For every camera that needs
an extrinsic, the operator picks the pose in the 3-D browser GUI
(``spaces.extrinsic.gui_web``, >=4 clicked robot<->photo correspondences ->
``cv2.solvePnP``) and CMA-ES then refines it against the SAM3 masks. If no warm
start is supplied the GUI is launched automatically and the fit BLOCKS until the
pose is saved.

Automatic cold-start fitting was removed: on the DROID third-person views roughly
half of each ``"robotic arm"`` mask is the mounting rail and the operator, and a
silhouette-only search through that produced confidently wrong extrinsics.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

from spaces.config import apply_config, find_config_path
from spaces.extrinsic.cei_adapter import (
    camera_mask_dir,
    default_joint_names_for,
    default_joint_source_for_camera,
    default_urdf_for_camera,
    find_cei_episode_jsons,
    prepare_cei_inputs,
)


def _load_joint_names(path: str | None, values: list[str] | None) -> list[str] | None:
    if values:
        return list(values)
    if path:
        with open(path, "r", encoding="utf-8") as f:
            return list(json.load(f))
    return None


def _episode_extrinsic_json(args: argparse.Namespace, input_root: Path,
                            episode_json: Path, camera: str) -> Path | None:
    """Per-episode output path under --extrinsic_root, or None if not enabled."""
    root = getattr(args, "extrinsic_root", None)
    if not root:
        return None
    from spaces import layout
    ep_dir = Path(episode_json).parent
    try:
        rel = ep_dir.relative_to(Path(input_root))
    except ValueError:
        rel = Path(ep_dir.parent.name) / ep_dir.name
    return layout.extrinsic_json(Path(root).expanduser().resolve(), rel, camera)


def _result_dir(dataset_root: Path, camera: str) -> Path:
    # Per-DATASET (shared across episodes): the camera rig is fixed, so one
    # extrinsic per camera applies to every episode of the same setup.
    return dataset_root / f"{camera}_ext_param"


def _overlay_dir(dataset_root: Path, camera: str) -> Path:
    return dataset_root / f"{camera}_ext_overlay"


def _build_fit_cmd(
    args: argparse.Namespace,
    prep: dict,
    masks_dir: Path,
    out_json: Path,
    overlay_dir: Path | None,
) -> list[str]:
    # The solver runs as a subprocess, so it resolves its OWN config. Without
    # this, `fit_cei --config my.yaml` silently left every
    # `extrinsic.fit_extrinsic:` key at the default file's value — the child had
    # no idea which config the parent was told to use.
    cfg_path = find_config_path(getattr(args, "config", None))
    cmd = [
        sys.executable,
        "-m",
        "spaces.extrinsic.fit_extrinsic",
    ] + (["--config", str(cfg_path)] if cfg_path else []) + [
        "--urdf",
        args.urdf,
        "--joints",
        prep["joints"],
        "--joint_names_json",
        prep["joint_names"],
        "--intrinsics",
        prep["intrinsics"],
        "--masks_dir",
        str(masks_dir),
        "--n_select",
        str(args.n_select),
        "--min_area_frac",
        str(args.min_area_frac),
        "--n_points_per_link",
        str(args.n_points_per_link),
        "--refine_iters",
        str(args.refine_iters),
        "--refine_size",
        str(args.refine_size),
        "--device",
        args.device,
        "--output",
        str(out_json),
        # fit_cei renders its own RGB overlay video (over the CEI video frames)
        # next to out_json below; suppress the solver's mask-space one to avoid
        # rendering it twice / overwriting.
        "--no_overlay_video",
    ]
    if overlay_dir is not None and args.debug and not args.no_debug_overlay:
        cmd.extend(["--debug_overlay_dir", str(overlay_dir)])
    # COARSE pre-stage: on by default only for the DROID warm start, whose pose is
    # tens of cm out and therefore unreachable by the finetune's ~0.5 cm steps.
    coarse = getattr(args, "coarse_iters", None)
    if coarse is None:
        coarse = 4000 if getattr(args, "warm_start", "droid") == "droid" else 0
    if int(coarse) > 0:
        cmd.extend([
            "--coarse_iters", str(int(coarse)),
            "--coarse_sigma_trans", str(float(getattr(args, "coarse_sigma_trans", 0.10))),
            "--coarse_sigma_rot_deg", str(float(getattr(args, "coarse_sigma_rot_deg", 10.0))),
            "--coarse_size", str(int(getattr(args, "coarse_size", 320))),
        ])
    if not args.init_extrinsic:
        raise SystemExit(
            "internal error: _build_fit_cmd called without a warm start; every "
            "supported mode refines one (--warm_start gui | droid).")
    cmd.extend(["--init_T_json",
                str(Path(args.init_extrinsic).expanduser().resolve())])
    return cmd


def _render_rgb_overlay(args: argparse.Namespace, prep: dict, masks_dir: Path,
                        out_json: Path, episode_json: Path) -> str | None:
    """Render a full-episode overlay video (URDF silhouette in red over the CEI
    RGB frames, GT mask uncovered in green) next to ``out_json`` (overlay.mp4)."""
    import glob
    import cv2
    import numpy as np
    from spaces.extrinsic.camera import Intrinsics
    from spaces.extrinsic.overlay import render_overlay_video
    from spaces.extrinsic.urdf_loader import parse_urdf, sample_link_points

    ext = json.loads(Path(out_json).read_text())
    T = np.asarray(ext["T_cam_in_urdf_root"], dtype=np.float32)
    I = ext["intrinsics"]
    intr = Intrinsics(I["fx"], I["fy"], I["cx"], I["cy"], I["width"], I["height"])
    joints = np.load(prep["joints"])
    names = json.loads(Path(prep["joint_names"]).read_text())

    video = episode_json.parent / ("wrist1.mp4" if args.camera == "wrist" else f"{args.camera}.mp4")
    frames = None
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        frames = []
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2RGB))
        cap.release()

    mfiles = sorted(glob.glob(str(Path(masks_dir) / "*.png")))
    from spaces.extrinsic.mask_io import read_masks
    masks = read_masks(mfiles) or None

    # Frame budget. The overlay exists to be eyeballed, and every frame costs an FK
    # + projection + splat pass, so rendering all ~300 of them is wasteful when
    # nobody is going to scrub it. --warm_start droid is unattended, so it defaults
    # to a short, evenly-spaced sample; the GUI path keeps the full episode because
    # the operator reviews it in the dashboard and wants to scrub.
    budget = getattr(args, "overlay_max_frames", None)
    if budget is None:
        budget = 48 if getattr(args, "_droid_auto", False) else 0
    budget = int(budget)
    n_avail = min(len(joints), len(frames) if frames is not None else len(joints),
                  len(masks) if masks else 10 ** 9)
    fps = 30.0
    if 0 < budget < n_avail:
        keep = np.unique(np.linspace(0, n_avail - 1, budget).astype(int))
        joints = joints[keep]
        if frames is not None:
            frames = [frames[i] for i in keep]
        if masks:
            masks = [masks[i] for i in keep]
        # Keep the clip watchable rather than a 48-frame flicker.
        fps = max(2.0, min(10.0, len(keep) / 6.0))
        print(f"[fit_cei] overlay: {len(keep)}/{n_avail} evenly-spaced frames "
              f"at {fps:.0f} fps (--overlay_max_frames {budget})")

    model = parse_urdf(args.urdf)
    sample_link_points(model, n_points_per_link=args.n_points_per_link, verbose=False)
    return render_overlay_video(
        overlay_video_path(out_json),
        model=model, joint_name_to_idx={n: i for i, n in enumerate(names)},
        joints_all=joints, T_cam_in_root=T, intr=intr,
        frames=frames, masks=masks, fps=fps, device=args.device,
    )


def overlay_video_path(out_json: Path | str) -> Path:
    """Where a fit's debug overlay goes: ``<out_json without .json>.overlay.mp4``.

    Named after the fit, not the directory: every pool member lives in the same
    ``pool/`` dir, so a fixed ``overlay.mp4`` there would have each review
    overwrite the previous episode's video.
    """
    p = Path(out_json)
    return p.with_name(f"{p.stem}.overlay.mp4")


def _droid_warm_start(args: argparse.Namespace, episode_json: Path,
                      out_json: Path) -> Path | None:
    """Write ``init_extrinsic.json`` from DROID's own stored extrinsic.

    The unattended alternative to the browser picker. The pose is far too coarse
    to use as-is, so ``--coarse_iters`` defaults on for this mode and the caller
    refines it (coarse then fine) exactly as it would refine a hand-picked pose.

    Returns ``None`` when this episode/camera has no stored pose to seed from —
    notably the ``wrist`` camera, whose DROID extrinsic is per-frame because the
    camera is gripper-mounted. The caller then falls back to the picker.
    """
    from spaces.extrinsic.cei_adapter import droid_stored_init_extrinsic, load_cei_episode

    data = load_cei_episode(episode_json)
    blob = droid_stored_init_extrinsic(data, args.camera)
    if blob is None:
        return None
    warm_dir = out_json.parent / "extrinsic_warmstart"
    warm_dir.mkdir(parents=True, exist_ok=True)
    init_json = warm_dir / "init_extrinsic_droid.json"
    init_json.write_text(json.dumps(blob, indent=2) + "\n")
    print(f"[fit_cei] warm start from DROID's stored extrinsic "
          f"({blob['source']}) -> {init_json}")
    return init_json


def _published_extrinsic_usable(path: Path) -> bool:
    """Does this published per-episode pose hold something a renderer can use?

    A bare existence check would accept a truncated or half-written JSON as done
    and fail later at render time, so parse it and require the pose matrix.
    """
    try:
        blob = json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001 - missing, truncated or not JSON
        return False
    T = blob.get("T_cam_in_urdf_root") or blob.get("T_cam_in_root")
    return isinstance(T, list) and len(T) == 4


def _published_iou(path: Path):
    """This episode's recorded overlap, for the log line (None if absent)."""
    try:
        blob = json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001
        return None
    asg = blob.get("assigned") or {}
    return asg.get("iou", (blob.get("fit_stats") or {}).get("iou_final"))


def _publish_episode_extrinsic(args: argparse.Namespace, input_root: Path,
                               episode_json: Path, camera: str, src_json: Path,
                               status: str, masks_dir: Path | None = None,
                               iou: float | None = None) -> Path | None:
    """Write THIS episode's resolved pose (+ overlay) under ``--extrinsic_root``.

    ``--stream`` decides per episode whether to reuse a pooled pose (``copied``) or
    fit a fresh one (``fitted``). Either way the episode ends up *using* a specific
    pose, so that pose is published to the episode's own dir — otherwise a copied
    episode leaves nothing behind, the renderer has to re-derive the assignment
    from ``extrinsic_map.json``, and the dashboard cannot show either a per-episode
    state or an overlay to check it by.

    ``iou`` is THIS episode's measured overlap and is recorded under ``assigned``.
    It must not be confused with ``fit_stats.iou_final``, which for a copied pose
    belongs to the episode the pose was originally fitted from — reporting that as
    this episode's quality would overstate a reused pose.

    The overlay is rendered from the published pose (capped, like every unattended
    overlay) unless one is already there or ``--no_debug_overlay`` is set.
    """
    dest = _episode_extrinsic_json(args, input_root, episode_json, camera)
    src = Path(src_json)
    if dest is None or not src.is_file():
        return None
    if dest.resolve() == src.resolve():
        return dest                      # already the published copy; nothing to do
    dest.parent.mkdir(parents=True, exist_ok=True)
    try:
        blob = json.loads(src.read_text())
    except Exception:  # noqa: BLE001 - a half-written source is not worth crashing on
        return None
    blob["assigned"] = {"status": status, "from": str(src),
                        "episode": Path(episode_json).stem, "camera": camera,
                        "iou": (float(iou) if iou is not None else None)}
    dest.write_text(json.dumps(blob, indent=2) + "\n")

    ov = overlay_video_path(dest)
    if getattr(args, "no_debug_overlay", False) or ov.is_file():
        return dest
    try:
        _render_overlay_for_pose(args, episode_json, camera, dest, masks_dir, ov)
    except Exception as exc:  # noqa: BLE001 - the pose is the deliverable, not the video
        print(f"[fit_cei] overlay for {camera} not rendered: "
              f"{type(exc).__name__}: {exc}", file=sys.stderr)
    return dest


def _render_overlay_for_pose(args: argparse.Namespace, episode_json: Path, camera: str,
                             ext_json: Path, masks_dir: Path | None, out_mp4: Path):
    """Render an overlay for an arbitrary already-written extrinsic JSON.

    Decides WHICH frames to draw first, then reads only those. The overlay is
    capped (48 frames by default for an unattended fit), and on a network mount
    reading and colour-converting all ~316 frames plus every mask PNG to throw 85%
    of them away is the most expensive thing in the whole step.
    """
    import glob as _glob
    import time as _time

    import cv2
    import numpy as np

    from spaces.extrinsic.camera import Intrinsics
    from spaces.extrinsic.cei_adapter import (
        default_joint_names_for, default_joint_source_for_camera, extract_joints,
        load_cei_episode,
    )
    from spaces.extrinsic.overlay import render_overlay_video
    from spaces.extrinsic.urdf_loader import parse_urdf, sample_link_points

    t0 = _time.time()
    blob = json.loads(Path(ext_json).read_text())
    T = np.asarray(blob["T_cam_in_urdf_root"], dtype=np.float32)
    I = blob["intrinsics"]
    intr = Intrinsics(I["fx"], I["fy"], I["cx"], I["cy"], I["width"], I["height"])

    data = load_cei_episode(episode_json)
    src = args.joint_source or default_joint_source_for_camera(camera)
    joints, inferred, _ = extract_joints(data, source=src)
    names = default_joint_names_for(camera, src) or inferred

    video = Path(episode_json).parent / (
        "wrist1.mp4" if camera == "wrist" else f"{camera}.mp4")
    mask_files = (sorted(_glob.glob(str(Path(masks_dir) / "*.png")))
                  if masks_dir and Path(masks_dir).is_dir() else [])

    # ── how many frames exist, and which of them to draw ──
    n_v = 0
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        n_v = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        cap.release()
    n = min(len(joints),
            n_v if n_v else len(joints),
            len(mask_files) if mask_files else 10 ** 9)
    if n <= 0:
        return
    budget = getattr(args, "overlay_max_frames", None)
    budget = 48 if budget is None else int(budget)
    keep = (np.unique(np.linspace(0, n - 1, budget).astype(int)).tolist()
            if 0 < budget < n else list(range(n)))
    keep_set = set(keep)
    fps = 30.0 if len(keep) == n else max(2.0, min(10.0, len(keep) / 6.0))

    # ── read only the kept frames / masks ──
    frames = None
    if video.is_file():
        cap = cv2.VideoCapture(str(video))
        frames, i = [], 0
        while i < n:
            ok, fr = cap.read()
            if not ok:
                break
            if i in keep_set:            # decode is sequential; convert only these
                frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            i += 1
        cap.release()
    masks = None
    if mask_files:
        from spaces.extrinsic.mask_io import read_masks
        masks = read_masks([mask_files[i] for i in keep])
    joints = joints[keep]

    model = parse_urdf(args.urdf)
    sample_link_points(model, n_points_per_link=args.n_points_per_link, verbose=False)
    render_overlay_video(out_mp4, model=model,
                         joint_name_to_idx={x: i for i, x in enumerate(names)},
                         joints_all=joints, T_cam_in_root=T, intr=intr,
                         frames=frames, masks=masks, fps=fps, device="cpu")
    print(f"[fit_cei] overlay -> {out_mp4}  "
          f"({len(keep)}/{n} frames, {_time.time() - t0:.1f}s)")
    budget = getattr(args, "overlay_max_frames", None)
    budget = 48 if budget is None else int(budget)
    fps = 30.0
    if 0 < budget < n:
        keep = np.unique(np.linspace(0, n - 1, budget).astype(int))
        joints = joints[keep]
        if frames is not None:
            frames = [frames[i] for i in keep]
        if masks:
            masks = [masks[i] for i in keep]
        fps = max(2.0, min(10.0, len(keep) / 6.0))

    model = parse_urdf(args.urdf)
    sample_link_points(model, n_points_per_link=args.n_points_per_link, verbose=False)
    render_overlay_video(out_mp4, model=model,
                         joint_name_to_idx={x: i for i, x in enumerate(names)},
                         joints_all=joints, T_cam_in_root=T, intr=intr,
                         frames=frames, masks=masks, fps=fps, device="cpu")
    print(f"[fit_cei] overlay -> {out_mp4}")


def _run_one(args: argparse.Namespace, input_root: Path, dataset_root: Path | None,
             episode_json: Path, *, out_json: Path | None = None,
             write_overlay_video: bool = True,
             force_overlay_video: bool = False) -> dict:
    if out_json is None:
        out_json = (_episode_extrinsic_json(args, input_root, Path(episode_json),
                                           args.camera)
                    or _result_dir(dataset_root, args.camera) / "extrinsic.json")
    if not args.init_extrinsic:
        # Two sources of a warm start; both are then CMA-ES refined below.
        import copy as _copy
        init_json = None
        from_droid = False
        if getattr(args, "warm_start", "droid") == "droid":
            init_json = _droid_warm_start(args, Path(episode_json), Path(out_json))
            from_droid = init_json is not None
            if init_json is None:
                print(f"[fit_cei] no stored DROID extrinsic for camera "
                      f"{args.camera!r} (the wrist pose is per-frame) — falling back "
                      f"to the browser picker", flush=True)
        if init_json is None:
            init_json, _ = _gui_pick_warm_start(args, Path(episode_json), Path(out_json))
        args = _copy.copy(args)
        args.init_extrinsic = str(init_json)
        # An unattended fit gets no operator review, so mark it: the overlay is then
        # rendered by default (and kept short) as the only artefact to check it by.
        args._droid_auto = from_droid
    out_json = Path(out_json)
    param_dir = out_json.parent
    param_dir.mkdir(parents=True, exist_ok=True)
    # Per-frame debug overlays (PNG dir) only for the primary/shared fit written
    # under a dataset_root; pool-member fits skip them for speed.
    overlay_dir = None
    # An unattended (droid) fit has no operator review, so the overlay is the only
    # artefact anyone can check it against -> render it by default there. It is cheap
    # because --overlay_max_frames caps the frame count for that mode.
    _auto_overlay = bool(getattr(args, "_droid_auto", False))
    want_overlay = (write_overlay_video and (args.debug or _auto_overlay)
                    and not args.no_debug_overlay and dataset_root is not None)
    # The overlay VIDEO is what the operator reviews, so it is needed even for a
    # pool-member fit that skips the per-frame PNG dir.
    want_video = ((want_overlay or force_overlay_video)
                  and not args.no_debug_overlay)
    if want_overlay:
        overlay_dir = _overlay_dir(dataset_root, args.camera)
        if overlay_dir.exists():
            shutil.rmtree(overlay_dir)
        overlay_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{args.camera}_ext_prep_") as tmp:
        prep_dir = Path(tmp)
        joint_names = _load_joint_names(args.joint_names_json, args.joint_names)
        if joint_names is None:
            joint_names = default_joint_names_for(args.camera, args.joint_source)
        prep = prepare_cei_inputs(
            episode_json=episode_json,
            output_dir=prep_dir,
            camera=args.camera,
            joint_source=args.joint_source,
            joint_names=joint_names,
            fallback_intrinsics_at_source_size={
                "fx": args.fallback_fx,
                "fy": args.fallback_fy,
                "cx": args.fallback_cx,
                "cy": args.fallback_cy,
            },
            fallback_hfov_deg=args.fallback_hfov_deg,
            fallback_vfov_deg=args.fallback_vfov_deg,
        )
        masks_dir = camera_mask_dir(args.mask_root, episode_json, input_root, args.camera)
        if not masks_dir.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {masks_dir}")
        cmd = _build_fit_cmd(args, prep, masks_dir, out_json, overlay_dir)
        print(f"[fit_cei] running {episode_json} camera={args.camera} -> {out_json}")
        subprocess.run(cmd, check=True)
        overlay_video = None
        if want_video:
            try:
                overlay_video = _render_rgb_overlay(args, prep, masks_dir, out_json, episode_json)
                if overlay_video:
                    print(f"[fit_cei] wrote overlay video -> {overlay_video}")
            except Exception as exc:
                print(f"[fit_cei] overlay video failed (fit still saved): {exc}")
    return {
        "status": "OK",
        "episode_json": str(episode_json),
        "camera": args.camera,
        "output": str(out_json),
        "overlay_dir": None if overlay_dir is None else str(overlay_dir),
        "overlay_video": overlay_video if want_video else None,
        "masks_dir": str(masks_dir),
        "iou_final": _read_iou_final(out_json),
    }


def _read_iou_final(out_json: Path) -> float | None:
    try:
        blob = json.loads(Path(out_json).read_text())
        return float(blob.get("fit_stats", {}).get("iou_final"))
    except Exception:
        return None


def fit_single(args: argparse.Namespace, input_root: Path, episode_json: Path,
               out_json: Path, *, force_overlay_video: bool = False) -> float:
    """Fit ONE episode's extrinsic to ``out_json`` and return its mean IoU.

    Used as the ``fit_fn`` for streaming pool estimation: it writes a
    ``fit_extrinsic``-style JSON (``T_cam_in_urdf_root`` + intrinsics +
    ``fit_stats.iou_final``) to ``out_json``. No debug overlay video (kept
    lean for the many-pose case) unless ``force_overlay_video`` — the operator
    review needs one."""
    # write_overlay_video=False keeps the per-frame PNG dir off for pool members,
    # but --debug must still produce the overlay VIDEO: in --stream mode every fit
    # comes through here, so gating the video on write_overlay_video meant --debug
    # silently did nothing and only a dashboard review ever rendered one.
    rec = _run_one(args, input_root, None, Path(episode_json),
                   out_json=Path(out_json), write_overlay_video=False,
                   force_overlay_video=(force_overlay_video
                                        or bool(getattr(args, "debug", False))))
    iou = rec.get("iou_final")
    return float(iou) if iou is not None else 0.0


def _request_warm_start(args: argparse.Namespace, episode_json: Path,
                        warm_dir: Path, init_json: Path,
                        rid: Optional[str] = None) -> tuple[Path, str]:
    """Ask the pipeline dashboard for a warm start and BLOCK until it arrives.

    The dashboard (``spaces.pipeline.dashboard``) mounts the same picker the
    standalone path uses; this only moves *who* serves it. Waiting here is what
    blocks the extrinsic stage — and therefore every render that needs this pose.
    """
    import urllib.error
    import urllib.request

    base = str(args.warmstart_server).rstrip("/")
    payload = {
        "episode_json": str(Path(episode_json).expanduser().resolve()),
        "camera": args.camera,
        "output": str(warm_dir),
        "mask_root": str(args.mask_root) if args.mask_root else None,
        "joint_source": args.joint_source,
        "fallback": {"fx": args.fallback_fx, "fy": args.fallback_fy,
                     "cx": args.fallback_cx, "cy": args.fallback_cy,
                     "hfov_deg": args.fallback_hfov_deg,
                     "vfov_deg": args.fallback_vfov_deg},
    }
    if rid is None:
        req = urllib.request.Request(
            f"{base}/api/pnp/request", method="POST",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            info = json.loads(resp.read())
        rid = info["id"]
    else:
        # Re-pick after the operator discarded the fit: rewind the SAME request
        # so the panel shows the picker it already has loaded.
        _post_json(f"{base}/api/pnp/{rid}/rewind", {})
    print("\n" + "=" * 74)
    print(f"[fit_cei] WAITING FOR OPERATOR: camera '{args.camera}', episode "
          f"{Path(episode_json).stem}")
    print(f"[fit_cei] open the dashboard and pick the pose: {base}/")
    print("[fit_cei] the pipeline is BLOCKED here until the warm start is saved.")
    print("=" * 74 + "\n", flush=True)

    waited = 0.0
    while True:
        if init_json.is_file():
            break
        try:
            with urllib.request.urlopen(f"{base}/api/pnp/{rid}", timeout=15) as resp:
                st = json.loads(resp.read())
            if st.get("status") == "done":
                break
            if st.get("status") == "failed":
                raise RuntimeError(f"dashboard picker failed: {st.get('error')}")
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"lost contact with the dashboard at {base} ({exc}); cannot obtain a "
                f"warm start") from exc
        time.sleep(2.0)
        waited += 2.0
        if waited % 60 < 2.0:
            print(f"[fit_cei] still waiting for the {args.camera} pick "
                  f"({int(waited // 60)} min) — {base}/", flush=True)
    if not init_json.is_file():
        raise RuntimeError(f"dashboard reported done but {init_json} is missing")
    print(f"[fit_cei] warm start received -> {init_json}", flush=True)
    return init_json, rid


def _post_json(url: str, payload: dict) -> dict:
    import urllib.request

    req = urllib.request.Request(url, method="POST",
                                 data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read() or b"{}")


def _request_review(args: argparse.Namespace, rid: str, out_json: Path,
                    episode_json: Path) -> str:
    """Hand the finished fit to the operator and BLOCK on approve / discard.

    A saved pose is only a warm start; CMA-ES refines it but can still land on a
    pose that looks plausible by IoU and is wrong. So the fit is not trusted until
    a human has watched its overlay: the projected URDF over the video, with the
    SAM3 mask left uncovered in green. Returns "approve" or "reject".
    """
    import urllib.error
    import urllib.request

    base = str(args.warmstart_server).rstrip("/")
    overlay = overlay_video_path(out_json)
    stats = {}
    try:
        stats = dict(json.loads(Path(out_json).read_text()).get("fit_stats") or {})
    except Exception:
        pass
    stats = {k: stats.get(k) for k in ("iou_init", "iou_final", "kept_initial", "mode")}
    _post_json(f"{base}/api/pnp/{rid}/review",
               {"overlay": str(overlay) if overlay.is_file() else None,
                "fit_stats": stats})
    print("\n" + "=" * 74)
    print(f"[fit_cei] WAITING FOR REVIEW: camera '{args.camera}', episode "
          f"{Path(episode_json).stem}")
    print(f"[fit_cei] watch the overlay in the dashboard and approve or discard: {base}/")
    print(f"[fit_cei] IoU {stats.get('iou_init')} -> {stats.get('iou_final')}")
    print("[fit_cei] the pipeline is BLOCKED here until you decide.")
    print("=" * 74 + "\n", flush=True)

    waited = 0.0
    while True:
        try:
            with urllib.request.urlopen(f"{base}/api/pnp/{rid}", timeout=15) as resp:
                st = json.loads(resp.read())
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"lost contact with the dashboard at {base} ({exc}); cannot get the "
                f"review decision") from exc
        decision = st.get("decision")
        if decision in ("approve", "reject"):
            print(f"[fit_cei] operator {decision}d the {args.camera} fit", flush=True)
            return decision
        time.sleep(2.0)
        waited += 2.0
        if waited % 60 < 2.0:
            print(f"[fit_cei] still waiting for the {args.camera} review "
                  f"({int(waited // 60)} min) — {base}/", flush=True)


def _gui_pick_warm_start(args: argparse.Namespace, episode_json: Path,
                         out_json: Path, rid: Optional[str] = None) -> tuple[Path, Optional[str]]:
    """Open the browser picker and BLOCK until the operator saves a pose.

    Returns the path of the saved ``init_extrinsic.json``.

    Opens the browser 3D warm-start picker (``spaces.extrinsic.gui_web``) and
    BLOCKS until the operator picks >=4 point correspondences and clicks *Save*
    (the GUI shuts itself down via ``--shutdown_after_save``). Then CMA-ES
    refines from that warm start into ``out_json`` and the streaming loop
    continues. Returns the mean IoU.
    """
    out_json = Path(out_json)
    warm_dir = out_json.parent / f"{out_json.stem}_warmstart"
    warm_dir.mkdir(parents=True, exist_ok=True)
    init_json = warm_dir / "init_extrinsic.json"

    if getattr(args, "warmstart_server", None):
        # Orchestrated run: a dashboard is already serving the picker, so post the
        # request there and wait. One page, one port, and the operator sees it in
        # the context of the whole run instead of a GUI appearing on a new port.
        return _request_warm_start(args, episode_json, warm_dir, init_json, rid)

    gui_cmd = [
        sys.executable, "-u", "-m", "spaces.extrinsic.gui_web",
        "--episode_json", str(episode_json),
        "--camera", args.camera,
        "--output", str(warm_dir),
        "--host", args.gui_host, "--port", str(args.gui_port),
        "--fallback_hfov_deg", str(args.fallback_hfov_deg),
        "--fallback_vfov_deg", str(args.fallback_vfov_deg),
        "--shutdown_after_save",
    ]
    if args.mask_root:
        gui_cmd += ["--mask_root", str(args.mask_root)]
    for flag, val in (("--fallback_fx", args.fallback_fx), ("--fallback_fy", args.fallback_fy),
                      ("--fallback_cx", args.fallback_cx), ("--fallback_cy", args.fallback_cy)):
        if val is not None:
            gui_cmd += [flag, str(val)]

    host_for_browser = "localhost" if args.gui_host in ("0.0.0.0", "", "::") else args.gui_host
    url = f"http://{host_for_browser}:{args.gui_port}/"
    print("\n" + "=" * 74)
    print(f"[fit_cei] UNESTIMATED camera '{args.camera}' for episode "
          f"{Path(episode_json).stem}.")
    print(f"[fit_cei] Launching the warm-start GUI and bouncing you to {url}")
    print("[fit_cei] In the browser: click >=4 robot<->photo point pairs, 'Solve PnP', "
          "then 'Save warm start'.")
    print("[fit_cei] The GUI closes itself on Save and the pipeline resumes with a "
          "CMA-ES refine (BLOCKING until then).")
    print("=" * 74 + "\n", flush=True)

    import signal as _sig
    import time as _time
    import urllib.request as _url
    import webbrowser as _wb

    proc = subprocess.Popen(gui_cmd)

    def _kill_gui():
        if proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def _on_term(*_):
        # fit_cei itself was terminated (e.g. orchestrator shutdown): kill the
        # GUI server so it doesn't linger holding the port, then bail out.
        _kill_gui()
        raise KeyboardInterrupt
    _old_term = _sig.signal(_sig.SIGTERM, _on_term)
    try:
        probe = f"http://127.0.0.1:{args.gui_port}/meta"
        ready = False
        for _ in range(240):                 # up to ~2 min for the server to come up
            if proc.poll() is not None:
                break
            try:
                _url.urlopen(probe, timeout=2).read()
                ready = True
                break
            except Exception:
                _time.sleep(0.5)
        if ready:
            print(f"[fit_cei] warm-start GUI is up -> opening {url} in your browser", flush=True)
            try:
                _wb.open(url)                # bounce to the web (no-op if headless)
            except Exception:
                pass
            print(f"[fit_cei] (if no browser opened, navigate to {url} — or tunnel: "
                  f"ssh -L {args.gui_port}:localhost:{args.gui_port} <user>@<server>)", flush=True)
        rc = proc.wait()                     # block until the human Saves (server self-shuts)
    finally:
        # Never leave the GUI server orphaned (holding the port) on error/interrupt.
        with contextlib.suppress(Exception):
            _sig.signal(_sig.SIGTERM, _old_term)
        _kill_gui()
    if rc != 0:
        raise RuntimeError(
            f"warm-start GUI exited with rc={rc} (interrupted before a warm start was saved).")
    if not init_json.is_file():
        raise RuntimeError(
            f"warm-start GUI exited without saving {init_json} (nothing to refine).")
    print(f"[fit_cei] warm start saved -> {init_json}")
    return init_json, None


def _warmstart_gui_fit(args: argparse.Namespace, input_root: Path,
                       episode_json: Path, out_json: Path) -> float:
    """The one supported estimation mode: GUI warm start, then CMA-ES finetune.

    With a dashboard attached the finished fit is then shown to the operator, who
    either approves it or discards it — and a discard loops straight back to the
    picker, because a fit nobody trusts is worse than no fit.
    """
    import copy

    review = bool(getattr(args, "warmstart_server", None)
                  and not getattr(args, "no_review", False))
    rid = None
    while True:
        init_json, rid = _gui_pick_warm_start(args, Path(episode_json),
                                              Path(out_json), rid)
        refine_args = copy.copy(args)
        refine_args.init_extrinsic = str(init_json)
        print(f"[fit_cei] CMA-ES finetuning the warm start -> {out_json}")
        iou = fit_single(refine_args, input_root, Path(episode_json), Path(out_json),
                         force_overlay_video=review)
        if not (review and rid):
            return iou
        if _request_review(args, rid, Path(out_json), Path(episode_json)) == "approve":
            return iou
        print(f"[fit_cei] the {args.camera} fit was discarded — picking again "
              f"(the previous pose is not used)", flush=True)


def _auto_fit(args: argparse.Namespace, input_root: Path, episode_json: Path,
              out_json: Path, init_ext: Path | None) -> float:
    """CMA-ES finetune of an **already-known** pose (a pooled extrinsic).

    Used when a camera drifted only a little: the previous pose is a valid warm
    start, so no human is needed. There is no cold-start variant — without a warm
    start the browser GUI is opened instead (:func:`_warmstart_gui_fit`)."""
    import copy

    if init_ext is None:
        return _warmstart_gui_fit(args, input_root, Path(episode_json), Path(out_json))
    a = copy.copy(args)
    a.init_extrinsic = str(init_ext)
    print(f"[fit_cei] CMA-ES finetune from pooled pose {init_ext} -> {out_json}")
    return fit_single(a, input_root, Path(episode_json), Path(out_json))


def _stream_main(args: argparse.Namespace, input_root: Path, dataset_root: Path,
                 episode_jsons: list[Path]) -> int:
    """Estimate a camera extrinsic for EVERY episode, and resume from what exists.

    One rule per (episode, camera):

        published pose under --extrinsic_root?  -> skip
        otherwise                               -> estimate it, then publish

    There is no pool, no reuse and no refit tiering. Those existed because a fresh
    estimate meant blocking on a human PnP pick, so it was worth scoring a pool of
    known poses to avoid one. With ``--warm_start droid`` an estimate is unattended
    and takes ~10 s, while scoring a pool costs ~0.2 s per member and every fit
    adds one -- so the avoidance machinery cost more than the thing it avoided and
    grew quadratically with the number of camera placements.

    Estimating per episode is also simply more correct: the rig is not always
    fixed, and a pose shared across episodes misprojects every episode recorded
    after the camera moved.

    Resume state is the published pose itself, so it survives deleting
    ``extrinsic_map.json`` (there no longer is one) and needs no side-car
    bookkeeping to stay consistent with what the renderer will read.
    """
    camera = args.camera
    print(f"[fit_cei] STREAM camera={camera}  per-episode estimation  "
          f"warm_start={getattr(args, 'warm_start', 'droid')}  "
          f"{len(episode_jsons)} episode(s)")

    done = fitted = failed = 0
    for i, episode_json in enumerate(episode_jsons):
        tag = f"({i + 1}/{len(episode_jsons)}) {episode_json.stem}[{camera}]"
        out_json = _episode_extrinsic_json(args, input_root, episode_json, camera)
        if out_json is None:
            # Without --extrinsic_root there is nowhere per-episode to put it; fall
            # back to the dataset-wide location rather than silently doing nothing.
            out_json = _result_dir(dataset_root, camera) / "extrinsic.json"

        if args.skip_existing and _published_extrinsic_usable(out_json):
            iou = _published_iou(out_json)
            print(f"[fit_cei] STREAM {tag}: already estimated "
                  f"(iou={iou}) -> {out_json}")
            done += 1
            continue

        masks_dir = camera_mask_dir(args.mask_root, episode_json, input_root, camera)
        if not masks_dir.is_dir():
            print(f"[fit_cei] STREAM SKIP {tag}: no masks at {masks_dir}",
                  file=sys.stderr)
            failed += 1
            if not args.continue_on_error:
                return 1
            continue

        t0 = time.time()
        try:
            out_json.parent.mkdir(parents=True, exist_ok=True)
            _run_one(args, input_root, dataset_root, episode_json, out_json=out_json)
        except Exception as exc:  # noqa: BLE001 - one bad episode must not stop the rest
            failed += 1
            print(f"[fit_cei] STREAM FAIL {tag}: {type(exc).__name__}: {exc}",
                  file=sys.stderr)
            if not args.continue_on_error:
                raise
            continue
        fitted += 1
        print(f"[fit_cei] STREAM {tag}: estimated (iou={_published_iou(out_json)}) "
              f"in {time.time() - t0:.1f}s -> {out_json}", flush=True)

    print(f"[fit_cei] STREAM done: {fitted} estimated, {done} already had a pose, "
          f"{failed} failed")
    return 1 if failed and not args.continue_on_error else 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Fit camera extrinsics from CEI-DROID data.")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--episode_json")
    src.add_argument("--input_dir")
    p.add_argument("--mask_root", required=True)
    p.add_argument("--dataset_root", default=None,
                   help="Where to write <camera>_ext_param/ (PER DATASET, shared "
                        "across episodes). Default: the CEI dataset root "
                        "(--input_dir, or the episode's data/droid_cei root).")
    p.add_argument("--camera", default="wrist", choices=["wrist", "ext1", "ext2"])
    p.add_argument("--urdf", default=None,
                   help="URDF to fit. Defaults per camera: gripper-only Robotiq "
                        "for 'wrist'; full-arm franka_robotiq (root=panda_link0) "
                        "for 'ext1'/'ext2'.")
    p.add_argument("--joint_source", default=None,
                   choices=["gripper", "qpos", "joint_positions"],
                   help="CEI frame field exported as joints. Defaults per camera: "
                        "'gripper' for wrist; 'qpos' (7 arm joints + gripper) for "
                        "ext1/ext2.")
    p.add_argument("--joint_names", nargs="+", default=None)
    p.add_argument("--joint_names_json", default=None)

    # Intrinsics fallback (CEI JSONs lack real calibration).
    p.add_argument("--fallback_fx", type=float, default=None)
    p.add_argument("--fallback_fy", type=float, default=None)
    p.add_argument("--fallback_cx", type=float, default=None)
    p.add_argument("--fallback_cy", type=float, default=None)
    p.add_argument("--fallback_hfov_deg", type=float, default=87.0,
                   help="Horizontal FoV (deg) to derive fallback fx from source_size "
                        "when --fallback_fx is not given. Default 87 (RealSense D435).")
    p.add_argument("--fallback_vfov_deg", type=float, default=58.0,
                   help="Vertical FoV (deg) to derive fallback fy. Default 58 (RealSense D435).")

    # Fit controls.
    p.add_argument("--n_select", type=int, default=16)
    p.add_argument("--min_area_frac", type=float, default=0.01)
    p.add_argument("--n_points_per_link", type=int, default=2000)
    p.add_argument("--refine_iters", type=int, default=1200)
    p.add_argument("--refine_size", type=int, default=480)
    p.add_argument("--device", default="cuda")
    p.add_argument("--extrinsic_root", default=None,
                   help="Write each fit to its OWN episode's dir under this root: "
                        "<root>/<outer>/<inner>/extrinsic/<cam>/extrinsic.json (plus the "
                        "overlay beside it), instead of one dataset-wide pose at "
                        "<dataset_root>/<cam>_ext_param/. Per-episode is correct whenever "
                        "the rig may move between recordings — a single DROID afternoon "
                        "can contain two camera placements. Typically "
                        "data/droid_cei_intermediate, matching where the masks and renders "
                        "for that episode live.")
    p.add_argument("--warm_start", choices=["droid", "gui"], default="droid",
                   help="Where the warm start comes from when --init_extrinsic is not "
                        "given. 'droid' (DEFAULT) seeds from DROID's own stored "
                        "<cam>_cam_extrinsics and refines it with a COARSE + FINE "
                        "CMA-ES pass, so the fit is unattended and the pipeline never "
                        "stops for a human. 'gui' opens the browser picker and BLOCKS "
                        "until you click correspondences and save. On a measured DROID "
                        "episode 'droid' matched the hand-picked result on both ext "
                        "cameras (IoU 0.6216 vs 0.6198 and 0.5648 vs 0.5647, poses "
                        "1-3 cm / 2-3 deg apart) — but that is ONE episode, and the "
                        "stored pose is 12-28 cm off before refinement, so verify the "
                        "overlay before trusting it on a new rig. Applies to ext1/ext2; "
                        "for the wrist camera (per-frame pose) it falls back to 'gui'.")
    p.add_argument("--overlay_max_frames", type=int, default=None,
                   help="Cap the debug overlay.mp4 at N evenly-spaced frames (0 = the "
                        "whole episode). Default: 48 with --warm_start droid, which is "
                        "unattended so the video only needs to be spot-checked; 0 with "
                        "'gui', where the operator scrubs it in the dashboard review.")
    p.add_argument("--coarse_iters", type=int, default=None,
                   help="Evaluations for the COARSE CMA-ES stage that precedes the "
                        "finetune. Default: 4000 with --warm_start droid (whose pose is "
                        "tens of cm out), 0 with 'gui' (a pick is already close). "
                        "Explicit value always wins.")
    p.add_argument("--coarse_sigma_trans", type=float, default=0.10,
                   help="Coarse translation step size, METRES (default 0.10).")
    p.add_argument("--coarse_sigma_rot_deg", type=float, default=10.0,
                   help="Coarse rotation step size, DEGREES (default 10).")
    p.add_argument("--coarse_size", type=int, default=320,
                   help="Mask resolution for the coarse stage (default 320).")
    p.add_argument("--init_extrinsic", default=None,
                   help="The 4x4 T_cam_in_root warm start to finetune (the GUI's "
                        "init_extrinsic.json). If omitted, the browser picker is opened "
                        "and the fit BLOCKS until a pose is saved. For a fixed rig the "
                        "same init applies to every episode of the camera.")

    # Batch / IO.
    p.add_argument("--skip_existing", action="store_true")
    p.add_argument("--continue_on_error", action="store_true")
    p.add_argument("--no_debug_overlay", action="store_true")
    p.add_argument("--debug", action="store_true",
                   help="render the debug overlay.mp4 (URDF silhouette over the RGB "
                        "video) for each fit. Off by default (the render adds ~40s "
                        "per fit); pass --debug to enable it.")

    # ── Streaming, reuse-aware estimation (pool + episode->extrinsic mapping) ──
    p.add_argument("--stream", action="store_true",
                   help="Estimate an extrinsic for EVERY episode under --input_dir and "
                        "resume from what is already published. One rule per "
                        "(episode, camera): a usable pose under --extrinsic_root means "
                        "skip, otherwise estimate and publish it. No pool, no reuse and "
                        "no refit tiering -- those existed to avoid a fresh estimate "
                        "back when that meant blocking on a human PnP pick.")
    p.add_argument("--no_review", action="store_true",
                   help="Do not ask the operator to approve a finished fit. With a "
                        "dashboard attached the default is to show the fit's overlay "
                        "video and block until it is approved or discarded (a discard "
                        "reopens the picker).")
    p.add_argument("--warmstart_server", default=None,
                   help="URL of a running spaces.pipeline.dashboard. When set, warm-start "
                        "picks are requested from it (one page, one port, shown in the "
                        "context of the run) instead of launching a standalone GUI. Set "
                        "automatically by the orchestrator.")
    p.add_argument("--gui_host", default="0.0.0.0",
                   help="Host for the warm-start GUI.")
    p.add_argument("--gui_port", type=int, default=8000,
                   help="Port for the warm-start GUI.")
    apply_config(p, "fitting.fit_cei")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    # ── Resolve camera-aware defaults ──
    if args.joint_source is None:
        args.joint_source = default_joint_source_for_camera(args.camera)
    if args.urdf is None:
        args.urdf = default_urdf_for_camera(args.camera)
        if args.urdf is None:
            raise SystemExit(
                f"No default URDF for camera {args.camera!r}; pass --urdf explicitly."
            )
        print(f"[fit_cei] camera={args.camera}: using default URDF {args.urdf}")
    if not Path(args.urdf).is_file():
        raise SystemExit(f"URDF not found: {args.urdf}")
    if args.init_extrinsic and not Path(args.init_extrinsic).expanduser().is_file():
        raise SystemExit(f"--init_extrinsic not found: {args.init_extrinsic}")
    print(f"[fit_cei] camera={args.camera} joint_source={args.joint_source}")

    if args.episode_json:
        episode_jsons = [Path(args.episode_json).expanduser().resolve()]
        input_root = episode_jsons[0].parents[2]
    else:
        input_root = Path(args.input_dir).expanduser().resolve()
        episode_jsons = find_cei_episode_jsons(input_root)

    # Extrinsics are stored PER DATASET (the camera rig is fixed across
    # episodes). Defaults to the CEI dataset root; override with --dataset_root.
    dataset_root = (Path(args.dataset_root).expanduser().resolve()
                    if args.dataset_root else input_root)
    print(f"[fit_cei] dataset_root={dataset_root} "
          f"-> {args.camera}_ext_param/extrinsic.json")

    if args.stream:
        return _stream_main(args, input_root, dataset_root, episode_jsons)

    records = []
    failed = 0
    for episode_json in episode_jsons:
        out_json = (_episode_extrinsic_json(args, input_root, episode_json, args.camera)
                    or _result_dir(dataset_root, args.camera) / "extrinsic.json")
        if args.skip_existing and out_json.is_file():
            print(f"[fit_cei] SKIP existing: {out_json}")
            records.append({"status": "SKIP", "episode_json": str(episode_json), "output": str(out_json)})
            continue
        try:
            records.append(_run_one(args, input_root, dataset_root, episode_json))
        except Exception as exc:
            failed += 1
            print(f"[fit_cei] FAIL {episode_json}: {exc}")
            records.append({"status": "FAIL", "episode_json": str(episode_json), "error": str(exc)})
            if not args.continue_on_error:
                raise

    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
