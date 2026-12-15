"""
Render a CEI-DROID episode through RoboGS using:

* the **fitted camera extrinsic** for that dataset
  (``data/droid_cei/<camera>_ext_param/extrinsic.json`` — produced by
  ``spaces.fitting.fit_cei`` / ``spaces.extrinsic.fit_extrinsic``), and
* the **CEI-aligned action trajectory** for the target embodiment
  (``data/droid_cei_intermediate/<EP>/<EP>/<EP>.qpos.npy`` — produced by
  ``spaces.cei.align_dataset``).

Optionally also **composite** the rendered target robot on top of the
ProPainter-inpainted background video for the same camera to produce a
"target embodiment doing the demonstration in the original scene" mp4
(uses the RoboGS render's per-pixel luminance as a soft alpha; skips
gracefully with a warning if the inpainted mp4 doesn't exist).

Glue / orchestration only — the actual rendering still happens inside
``spaces.rendering.render_embodiment`` (which wraps ``thirdparty/robogs``). This
script builds a single-view ``eval_camera_cei.json`` from the fitter's
``T_cam_in_urdf_root`` (which is exactly RoboGS's ``camtoworld`` since the
fitter's URDF root and the RoboGS franka_leap world are both ``panda_link0``),
sets the aligned ``.qpos.npy`` as the trajectory, and uses the RoboGS case's
calibrated capture pose as the FK bind pose, then invokes the renderer.

Run::

    python -m spaces.rendering.render_cei_episode \
        --episode_json data/droid_cei/<EP>/<EP>/<EP>.json \
        --camera ext1 --target franka_leap --export_video --composite

For the WRIST camera (mounted on the end-effector) the extrinsic is a static
``T_cam_in_gripper`` — it moves with the arm — and so cannot be used as a
single fixed ``camtoworld``. Pass ``--camera ext1`` or ``ext2`` (world-fixed
third-person cameras) for now.
"""

from __future__ import annotations

import argparse
import json
import shutil
import contextlib
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Optional

import numpy as np

from spaces import layout
from spaces.config import apply_config
from spaces.cpu_budget import thread_budget, usable_cores

from . import render_embodiment

_REPO_ROOT = Path(__file__).resolve().parents[3]


def _resolve_cameras(args: argparse.Namespace) -> list[str]:
    """The cameras to render, from ``--cameras`` (preferred) or ``--camera``.

    Order is preserved and duplicates dropped, so ``--cameras ext1 ext1`` does not
    rasterise the same view twice into the same directory.
    """
    raw = list(args.cameras) if args.cameras else [args.camera]
    cameras: list[str] = []
    for c in raw:
        if c not in cameras:
            cameras.append(c)
    if not cameras:
        raise SystemExit("no camera given: pass --camera or --cameras")
    if "wrist" in cameras:
        raise SystemExit("the wrist camera is gripper-mounted (its extrinsic is per-frame); "
                         "RoboGS's fixed-camera renderer needs a single static camtoworld. "
                         "Use ext1/ext2.")
    unknown = [c for c in cameras if c not in ("ext1", "ext2")]
    if unknown:
        raise SystemExit(f"unsupported camera(s) {unknown}: only the world-fixed ext1/ext2 "
                         f"can be rendered.")
    return cameras


def _parse_ext_json_by_camera(tokens: "Optional[list[str]]") -> dict:
    """Parse ``--ext_json_by_camera cam=path ...`` into ``{camera: Path}``."""
    out: dict = {}
    for tok in tokens or []:
        if "=" not in tok:
            raise SystemExit(f"--ext_json_by_camera expects CAM=PATH tokens, got {tok!r}")
        cam, path = tok.split("=", 1)
        out[cam.strip()] = Path(path).expanduser().resolve()
    return out


def _ep_relpath(episode_json: Path, in_root: Path) -> Path:
    """Relative path of an episode JSON under data/droid_cei."""
    try:
        return episode_json.resolve().relative_to(in_root.resolve())
    except ValueError:
        raise SystemExit(
            f"--episode_json {episode_json} is not inside --in_root {in_root}.\n"
            f"Pass the original CEI episode JSON under data/droid_cei/."
        )


def _read_extrinsic(extrinsic_json: Path) -> np.ndarray:
    """Return the fitted 4x4 T_cam_in_urdf_root as a numpy array."""
    data = json.loads(extrinsic_json.read_text())
    for key in ("T_cam_in_urdf_root", "T_cam_in_root", "T_cam_in_gripper"):
        if key in data:
            T = np.asarray(data[key], dtype=float).reshape(4, 4)
            return T
    raise SystemExit(
        f"{extrinsic_json}: no 4x4 'T_cam_in_urdf_root'/'T_cam_in_root'/'T_cam_in_gripper' key found."
    )


def _quat_wxyz_to_matrix(q) -> np.ndarray:
    """RoboGS stores rotations as (w, x, y, z); see ``mjcf_semantic_utils.py``."""
    w, x, y, z = (float(v) for v in q)
    n = (w * w + x * x + y * y + z * z) ** 0.5
    if n == 0:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w),     2 * (x * z + y * w)    ],
        [2 * (x * y + z * w),     1 - 2 * (x * x + z * z), 2 * (y * z - x * w)    ],
        [2 * (x * z - y * w),     2 * (y * z + x * w),     1 - 2 * (x * x + y * y)],
    ])


def _load_bridge(stats_json: Path):
    """Load the (scale, R, t) sim3 that maps robot/MJCF -> scene/COLMAP, i.e.
    ``P_scene = s * R @ P_robot + t``. Returns ``None`` if no transform is present."""
    if not stats_json.is_file():
        return None
    stats = json.loads(stats_json.read_text())
    tf = stats.get("transform")
    if tf is None:
        return None
    s = float(tf["scale"])
    R = _quat_wxyz_to_matrix(tf["rotation_quat"])
    t = np.asarray(tf["translation"], dtype=float).reshape(3)
    return s, R, t


def _camera_robot_to_scene(T_cam_in_robot: np.ndarray, bridge) -> np.ndarray:
    """Compose the fitter's MJCF-frame extrinsic into the COLMAP/scene frame.

    The bridge maps points robot -> scene as ``P_scene = s * R @ P_robot + t``.
    For a rigid camera pose ``[R_cam | c_cam]`` in the robot frame, the camera
    pose in scene/COLMAP is::

        R_cam_scene = R @ R_cam_robot               (uniform scale doesn't rotate)
        c_cam_scene = s * (R @ c_cam_robot) + t

    Intrinsics carry over unchanged: the scene is ``s×`` bigger but the camera
    origin moves to the same factor, so ``X / Z`` (and the projected pixel) is
    preserved.
    """
    s, R, t = bridge
    R_cam = T_cam_in_robot[:3, :3]
    c_cam = T_cam_in_robot[:3, 3]
    out = np.eye(4)
    out[:3, :3] = R @ R_cam
    out[:3, 3] = s * (R @ c_cam) + t
    return out


def _read_camera_intrinsics(extrinsic_json: Path, intrinsics_json: Path) -> tuple[np.ndarray, int, int]:
    """Read DROID camera intrinsics without depending on images or COLMAP."""
    extrinsic_data = json.loads(extrinsic_json.read_text())
    values = extrinsic_data.get("intrinsics")
    source = extrinsic_json
    if not isinstance(values, dict):
        if not intrinsics_json.is_file():
            raise SystemExit(
                f"DROID camera intrinsics not found in {extrinsic_json} or {intrinsics_json}"
            )
        values = json.loads(intrinsics_json.read_text())
        source = intrinsics_json

    try:
        fx = float(values["fx"])
        fy = float(values["fy"])
        cx = float(values["cx"])
        cy = float(values["cy"])
        width = int(values.get("width", values.get("image_width")))
        height = int(values.get("height", values.get("image_height")))
    except (KeyError, TypeError, ValueError) as exc:
        raise SystemExit(f"{source}: incomplete camera intrinsics: {exc}") from exc
    numeric = np.asarray([fx, fy, cx, cy], dtype=np.float64)
    if not np.all(np.isfinite(numeric)) or fx <= 0 or fy <= 0 or width <= 0 or height <= 0:
        raise SystemExit(f"{source}: invalid camera intrinsics or image dimensions")
    K = np.asarray([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)
    return K, width, height


def _write_camera_configs(out_json: Path, views: "list[dict]") -> None:
    """Write one self-contained fixed-camera config holding EVERY view.

    Several views in one config is what lets a single ``Runner.eval`` rasterise
    both of an episode's cameras from one deformation pass: the eval loop is
    frame-outer / view-inner, so the MuJoCo FK and the Gaussian transform (~53% of
    a render, measured) are paid once instead of per camera.
    """
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps({
        "views": {v["view"]: {
            "camtoworld": np.asarray(v["T"], dtype=float).reshape(4, 4).tolist(),
            "K": np.asarray(v["K"], dtype=float).reshape(3, 3).tolist(),
            "width": int(v["width"]),
            "height": int(v["height"]),
        } for v in views}
    }, indent=2))


def _write_camera_config(
    out_json: Path,
    view_name: str,
    T_camtoworld: np.ndarray,
    K: np.ndarray,
    width: int,
    height: int,
) -> None:
    """Write a self-contained fixed camera; no COLMAP sample is required."""
    _write_camera_configs(out_json, [{"view": view_name, "T": T_camtoworld,
                                      "K": K, "width": width, "height": height}])


def _load_bind_pose(
    target: str,
    asset_root: Path,
    trajectory_dim: int,
    override: Optional[Path] = None,
) -> tuple[Path, np.ndarray]:
    """Load the joint pose in which the target Gaussian model was captured.

    MuJoCo deformation applies ``T(q_t) @ inverse(T(q_bind))`` to each
    semantic Gaussian group.  Consequently this pose must describe the PLY's
    capture/bind state; the first frame of an unrelated CEI trajectory is not
    a valid substitute.
    """
    if override is not None:
        bind_path = override.expanduser().resolve()
    else:
        case_layout = dict(render_embodiment._generic_layout(target, asset_root))
        case_layout.update(render_embodiment.CASES.get(target, {}))
        relative_path = case_layout.get("bind_pose")
        if not relative_path:
            raise SystemExit(
                f"RoboGS case '{target}' does not define a bind pose. "
                "Pass --bind_pose explicitly."
            )
        bind_path = (asset_root.expanduser().resolve() / relative_path).resolve()

    if not bind_path.is_file():
        raise SystemExit(
            f"FK bind pose not found: {bind_path}\n"
            "Provide the joint pose used when the semantic Gaussian PLY was captured "
            "via --bind_pose."
        )

    bind_pose = np.load(bind_path).astype(np.float32)
    if bind_pose.ndim != 1:
        raise SystemExit(f"{bind_path}: expected a 1-D FK bind pose, got shape {bind_pose.shape}")
    if bind_pose.shape[0] != trajectory_dim:
        raise SystemExit(
            f"{bind_path}: bind pose has {bind_pose.shape[0]} joints, but the aligned "
            f"trajectory has {trajectory_dim}."
        )
    if not np.all(np.isfinite(bind_pose)):
        raise SystemExit(f"{bind_path}: FK bind pose contains non-finite values")
    return bind_path, bind_pose


def main() -> int:
    p = argparse.ArgumentParser(
        description="Render a CEI episode via RoboGS using fitted extrinsics + CEI-aligned actions.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--episode_json", required=True,
                   help="Source CEI-DROID episode JSON (under --in_root).")
    p.add_argument("--camera", default="ext1", choices=["ext1", "ext2", "wrist"],
                   help="Which fitted extrinsic to use. wrist is gripper-mounted (per-frame); "
                        "currently only ext1/ext2 (world-fixed) are supported.")
    p.add_argument("--cameras", nargs="+", default=None, metavar="CAM",
                   help="Render SEVERAL cameras of this episode in ONE pass (overrides "
                        "--camera). All views are rasterised from the same deformed frame, so "
                        "the per-frame MuJoCo FK + Gaussian transform -- ~53%% of a render, "
                        "measured -- is paid once for the whole set instead of once per "
                        "camera; a pair therefore costs deform + 2xrender rather than "
                        "2x(deform + render). Each camera still gets its own extrinsic, its "
                        "own composite and its own output dir, so the artifacts are identical "
                        "to two separate runs.")
    p.add_argument("--target", default="franka_leap",
                   help="Target embodiment (the aligned trajectory + a RoboGS case).")
    p.add_argument("--bind_pose", default=None,
                   help="FK bind/capture pose for the target semantic Gaussian model. Default: "
                        "the bind_pose configured by the target RoboGS case.")
    p.add_argument("--source", default="franka_robotiq",
                   help="Source embodiment (for the aligned dataset path; unused once aligned).")
    p.add_argument("--in_root", default="data/droid_cei")
    p.add_argument("--aligned_root", default=None,
                   help="Aligned dataset root; default data/droid_cei_intermediate.")
    p.add_argument("--extrinsic_root", default=None,
                   help="Root of the per-episode extrinsics written by fit_cei "
                        "(<root>/<ep>/<inner>/extrinsic/<cam>/extrinsic.json). Defaults "
                        "to the shared intermediate root. Kept separate from "
                        "--aligned_root: the two happen to coincide by default, but a "
                        "custom --aligned_root must not move where poses are read from.")
    p.add_argument("--ext_json", default=None,
                   help="Explicit path to the camera extrinsic JSON to use for THIS "
                        "episode. Overrides the automatic lookup. When omitted, the "
                        "renderer consults <in_root>/<camera>_ext_param/extrinsic_map.json "
                        "for a per-episode assignment (streaming reuse-aware fitting) and "
                        "falls back to <camera>_ext_param/extrinsic.json (the shared rig).")
    p.add_argument("--ext_json_by_camera", nargs="+", default=None, metavar="CAM=PATH",
                   help="Per-camera form of --ext_json for a multi-camera render, e.g. "
                        "'--ext_json_by_camera ext1=/a/extrinsic.json ext2=/b/extrinsic.json'. "
                        "A camera absent from the map falls back to the automatic lookup.")
    p.add_argument("--output_dir", default=None,
                   help="Render output dir. Default: "
                        "data/droid_cei_intermediate/<ep>/<inner>/renders/<target>_<camera>/. "
                        "Single-camera only -- with --cameras each camera needs its own dir, "
                        "so use --render_root.")
    p.add_argument("--render_root", default=None,
                   help="Root under which each camera's output dir is derived as "
                        "<root>/<ep>/<inner>/renders/<target>_<cam>/. This is how a "
                        "multi-camera render addresses its several outputs; ignored when "
                        "--output_dir is given. Default: the shared intermediate root.")
    p.add_argument("--export_video", action="store_true")
    p.add_argument("--export_video_fps", type=int, default=30)
    p.add_argument("--render_scale", type=float, default=1.0,
                   help="Render RoboGS at this fraction of the camera resolution (e.g. 0.5 = "
                        "half; render cost ~ scale^2). The composite upsamples the robot render "
                        "back to the background size, so the final output stays full res; <1 "
                        "trades some foreground sharpness for speed.")
    p.add_argument("--robogs_jobs_dir", default=None,
                   help="If set, submit the RoboGS render to a resident worker "
                        "(spaces.rendering.robogs_worker --serve --jobs_dir DIR) via its file "
                        "queue instead of spawning a fresh 4drender process — amortises the "
                        "RoboGS startup/model load across episodes. Prep + composite still run "
                        "here; only the render is offloaded.")
    p.add_argument("--composite", action="store_true",
                   help="After rendering, composite the target robot on top of the ProPainter-"
                        "inpainted background mp4 for the same camera (produces "
                        "<output_dir>/composite_over_inpainted.mp4). Skips with a warning if "
                        "the inpainted mp4 doesn't exist.")
    p.add_argument("--inpainted_root", default="data/droid_cei_intermediate",
                   help="Root of the inpainted mp4s (used by --composite).")
    p.add_argument("--inpainted_mp4", default=None,
                   help="Direct path to the inpainted background mp4 for this episode+camera. "
                        "If set, overrides the path derivation from --inpainted_root (useful when "
                        "the tree isn't the default <inpainted_root>/<ep>/<inner>/<cam>/<inner>/ layout).")
    p.add_argument("--mask_source", choices=["alpha", "urdf", "luminance"], default="alpha",
                   help="How to build the foreground mask for the composite. "
                        "'alpha' (default): the per-frame '<frame>_alpha.png' sidecar written by "
                        "RoboGS's rasterizer alpha (accurate; recommended). "
                        "'urdf': render a silhouette of the target embodiment's MJCF/URDF meshes "
                        "through the fitted camera and use that (debug — independent of the "
                        "Gaussian render). "
                        "'luminance': legacy fallback using max(R,G,B) > --mask_threshold on the "
                        "rendered PNG.")
    p.add_argument("--mask_threshold", type=int, default=6,
                   help="Only used by --mask_source luminance: threshold on max(R,G,B).")
    p.add_argument("--mask_hard", action="store_true",
                   help="Force a binary mask. With --mask_source alpha this drops the soft alpha "
                        "into {0, 1} via --mask_threshold (default 6 out of 255).")
    p.add_argument("--composite_only", action="store_true",
                   help="Reuse the rendered frames already under --output_dir and only "
                        "redo the video export + composite. Skips the RoboGS render "
                        "entirely, which is the expensive part -- use it after changing a "
                        "compositing option (e.g. the lightness match). Falls back to a "
                        "full render if no frames are there to reuse.")
    p.add_argument("--mask_root", default=None,
                   help="Where stage 2 wrote the SAM3 masks (default: --inpainted_root). "
                        "Used by the lightness normalisation to find the pixels the real "
                        "robot occupied.")
    p.add_argument("--no_relight", dest="relight", action="store_false",
                   help="Do not match the rendered robot's lightness to the real robot's. "
                        "By default the composite is scaled so its lightness matches the "
                        "source video under the SAM3 mask, measured where the render and "
                        "that mask overlap, which stops the robot reading as pasted on.")
    p.set_defaults(relight=True)
    p.add_argument("--relight_reference", choices=["scene", "robot"], default="robot",
                   help="What the render's lightness is matched TO. 'robot' (default) = "
                        "the pixels the real robot occupied, i.e. the thing being "
                        "replaced. 'scene' = everything outside the robot mask; that "
                        "sounds albedo-free but asks the robot to be as bright as the "
                        "ROOM, which nothing physical requires — measured on a DROID "
                        "episode it yielded gain 0.971 where 0.70 was needed, removing "
                        "almost none of the error (34.6 vs 38.3 for no correction).")
    p.add_argument("--frames_scratch", default=None, metavar="DIR",
                   help="Render the PNG frames to pod-local DIR instead of the shared "
                        "output dir, then copy only the mp4s back. A render writes ~2 "
                        "PNGs per frame (632 files / 46 MB for a 316-frame episode) and "
                        "reads them all back for ffmpeg; on a network mount that measured "
                        "16-18 s of export and 30-33 s of composite against 0.3 s and "
                        "4.4 s locally. Trade-off: the frames do NOT end up on the shared "
                        "volume, so --composite_only cannot resume and post-hoc frame "
                        "studies have nothing to read -- pass "
                        "--keep_frames to copy them back as well. $SPACES_FRAMES_SCRATCH "
                        "sets it for a whole run.")
    p.add_argument("--keep_frames", action="store_true",
                   help="With --frames_scratch, also copy the rendered PNGs back to the "
                        "shared output dir (keeps --composite_only working; forfeits most "
                        "of the I/O saving).")
    p.add_argument("--relight_fit", choices=["percentile", "meanstd"], default="meanstd",
                   help="How the correction is fitted. 'meanstd' (default) = gain+offset "
                        "matching the mean AND spread, so it fixes contrast as well as "
                        "level; scored best in 83 of 100 (episode, camera, target) cases "
                        "and on every target (mean |error| 22.9 vs 33.9 for a pure gain). "
                        "'percentile' = a pure gain matching --relight_percentile, which "
                        "cannot clip darks to black — prefer it if shadow detail in the "
                        "robot matters more than matching contrast.")
    p.add_argument("--relight_mode", choices=["luma", "rgb"], default="luma",
                   help="'luma': one gain for all channels, so the robot's own colour is "
                        "preserved (default). 'rgb': per-channel gain, which also corrects "
                        "white balance but tints the robot towards the scene.")
    p.add_argument("--relight_percentile", type=float, default=50.0,
                   help="Percentile of the lightness distribution to match (50 = median). "
                        "Higher (e.g. 90) matches lit surfaces instead of the whole body, "
                        "which tracks illumination more than albedo.")
    p.add_argument("--relight_clamp", type=float, default=5.0,
                   help="Largest correction allowed, as a factor: the gain is clamped to "
                        "[1/clamp, clamp] so a bad mask cannot blow out the render.")
    p.add_argument("--relight_frames", type=int, default=24,
                   help="Frames sampled to estimate the gain (one gain per clip, the median "
                        "over these samples).")
    p.add_argument("--mask_dilate", type=int, default=0,
                   help="Dilate the mask by N pixels (useful for --mask_source urdf which is "
                        "point-splat-based and has small holes).")
    p.add_argument("--device", default="cuda",
                   help="Device for --mask_source urdf (needs a CUDA GPU for FK + SDF).")
    p.add_argument("--render_output_frame", choices=["scene", "robot"], default="robot",
                   help="Frame the rasterizer renders in. "
                        "'robot' (default): no bridge is applied to either Gaussians or our "
                        "camera; the fitter's T_cam_in_panda_link0 is used directly. Recommended "
                        "because the multiview_mask_sim3 bridge in stats.json is approximate "
                        "(its optimizer often exits at max-evals with residual error). "
                        "'scene': use the bridge (matches the bundled franka_leap case but "
                        "amplifies any sim3 alignment residual on the camera).")
    p.add_argument("--no_bridge", action="store_true",
                   help="Force-skip the MJCF->COLMAP sim3 transform (equivalent to passing the "
                        "fitter's matrix unchanged). Implied by --render_output_frame robot.")
    p.add_argument("--dry_run", action="store_true",
                   help="Build the inputs and print the underlying robogs command without running it.")
    p.add_argument("--python", default=render_embodiment.DEFAULT_ROBOGS_PYTHON,
                   help="Python interpreter of the RoboGS env.")
    p.add_argument("--robogs_root", default=str(render_embodiment.DEFAULT_ROBOGS_ROOT),
                   help="the vendored RoboGS checkout — CODE only.")
    p.add_argument("--asset_root", default=str(render_embodiment.ASSET_ROOT),
                   help="root of the per-embodiment asset tree, "
                        "<asset_root>/<target>/{mjcf,data,robogs}/.")
    apply_config(p, "rendering.render_cei_episode")
    args = p.parse_args()

    cameras = _resolve_cameras(args)
    if len(cameras) > 1:
        # These three name ONE camera's artifact, so with several cameras they would
        # have to be silently ignored or silently applied to the wrong view. Refuse
        # instead: each has a per-camera form, or is derivable from a root.
        for flag, val, alt in (("--output_dir", args.output_dir, "--render_root"),
                               ("--inpainted_mp4", args.inpainted_mp4, "--inpainted_root"),
                               ("--ext_json", args.ext_json, "--ext_json_by_camera")):
            if val:
                raise SystemExit(f"{flag} names a single camera's artifact and cannot be "
                                 f"combined with --cameras {' '.join(cameras)}; use {alt}.")

    episode_json = Path(args.episode_json).expanduser().resolve()
    in_root = Path(args.in_root).expanduser().resolve()
    aligned_root = Path(args.aligned_root).expanduser().resolve() if args.aligned_root \
        else _REPO_ROOT / layout.DEFAULT_INTERMEDIATE_ROOT
    rel = _ep_relpath(episode_json, in_root)
    ext_root = (Path(args.extrinsic_root).expanduser().resolve()
                if args.extrinsic_root
                else _REPO_ROOT / layout.DEFAULT_INTERMEDIATE_ROOT)
    render_root = (Path(args.render_root).expanduser().resolve() if args.render_root
                   else _REPO_ROOT / layout.DEFAULT_INTERMEDIATE_ROOT)
    ext_by_camera = _parse_ext_json_by_camera(args.ext_json_by_camera)

    # --- 1b. bridge MJCF -> COLMAP/scene frame (RoboGS renders Gaussians in
    # scene frame; the fitter's matrix is in MJCF root frame). A property of the
    # TARGET, not of a camera, so it is resolved once for every view.
    # Resolved through render_embodiment so it follows the same asset layout and the same
    # semantic_{3,2}dgs discovery as every other RoboGS input. It used to be built by hand
    # as <robogs_root>/results/<target>/semantic_2dgs/stats.json, which no longer exists in
    # either respect -- and because a missing stats file is tolerated (the bridge is simply
    # skipped), the effect was silent: every render quietly fell back to the raw fitter
    # matrix instead of applying the MJCF->COLMAP bridge.
    stats_json = (render_embodiment.semantic_dir(args.target, Path(args.asset_root))
                  / "stats.json")
    bridge = None if (args.no_bridge or args.render_output_frame == "robot") else _load_bridge(stats_json)
    if bridge is None:
        if args.render_output_frame == "robot":
            bridge_note = "(bypassed: render_output_frame=robot; using fitter's matrix verbatim)"
        elif args.no_bridge:
            bridge_note = "(skipped: --no_bridge)"
        else:
            bridge_note = f"(no transform in {stats_json}; using raw fitter matrix)"
    else:
        _s, _R, _t = bridge
        bridge_note = (f"scale={_s:.5f}  translation={np.round(_t, 4).tolist()}  "
                       f"R det={np.linalg.det(_R):.3f}")

    # --- 1. fitted extrinsic for each camera (MJCF/robot frame) ---
    # Precedence: explicit --ext_json / --ext_json_by_camera > this EPISODE's own
    # pose under <extrinsic_root>/<ep>/<inner>/extrinsic/<cam>/ > per-episode
    # assignment in <camera>_ext_param/extrinsic_map.json > the shared
    # <camera>_ext_param/extrinsic.json (fixed-rig default).
    #
    # The per-episode pose comes first because the rig is not always fixed: one
    # DROID afternoon can hold two camera placements, and a dataset-wide pose then
    # misprojects every episode recorded after the camera moved.
    views: list[dict] = []
    for camera in cameras:
        if camera in ext_by_camera:
            ext_json, ext_src = ext_by_camera[camera], "cli(by_camera)"
        elif args.ext_json:
            ext_json, ext_src = Path(args.ext_json).expanduser().resolve(), "cli"
        else:
            per_ep = layout.extrinsic_json(ext_root, rel, camera)
            if per_ep.is_file():
                ext_json, ext_src = per_ep, "per-episode"
            else:
                from spaces.fitting.extrinsic_stream import resolve_episode_extrinsic
                ext_json = resolve_episode_extrinsic(in_root, camera, episode_json)
                ext_src = "mapping/shared"
        if not ext_json.is_file():
            raise SystemExit(f"fitted extrinsic not found for {camera}: {ext_json}\n"
                             f"Run spaces.fitting.fit_cei (or the warm-start GUI + fit_extrinsic) first.")
        print(f"[render_cei_episode] {camera}: extrinsic ({ext_src}) = {ext_json}")
        T_robot = _read_extrinsic(ext_json)
        intrinsics_json = ext_json.parent / "intrinsics.json"
        K, camera_width, camera_height = _read_camera_intrinsics(ext_json, intrinsics_json)

        # Optional reduced-resolution render: scale intrinsics + image size so RoboGS
        # rasterises fewer pixels (cost ~ scale^2). The composite
        # (_composite_over_inpainted) already resizes the robot render + alpha to the
        # background size, so the final output stays full res -- only the robot's
        # rendered sharpness is affected.
        if args.render_scale and float(args.render_scale) != 1.0:
            s = float(args.render_scale)
            K = K.copy(); K[:2, :] *= s
            camera_width = max(8, int(round(camera_width * s)))
            camera_height = max(8, int(round(camera_height * s)))
            print(f"[render_cei] {camera}: rendering at {camera_width}x{camera_height} "
                  f"(render_scale={s}); composite upsamples the robot to the background size")

        T = T_robot if bridge is None else _camera_robot_to_scene(T_robot, bridge)
        final_dir = (Path(args.output_dir).expanduser().resolve() if args.output_dir
                     else layout.render_dir(render_root, rel.parent, args.target, camera).resolve())
        views.append({"camera": camera, "view": f"cei_{camera}", "ext_json": ext_json,
                      "T_robot": T_robot, "T": T, "K": K,
                      "width": camera_width, "height": camera_height,
                      "final_dir": final_dir})
        final_dir.mkdir(parents=True, exist_ok=True)

    # --- 2. CEI-aligned trajectory for this episode ---
    # Keyed by target (a legacy target-less pair is migrated into its own target
    # dir on first sight), so one recording's masks/inpaint serve every target
    # while each target keeps its own trajectory.
    aligned_json = layout.resolve_aligned_json(aligned_root, rel.parent, rel.stem,
                                               args.target)
    aligned_npy = aligned_json.with_suffix(".qpos.npy")
    if not aligned_npy.is_file():
        raise SystemExit(
            f"aligned trajectory not found for target {args.target!r}: {aligned_npy}\n"
            f"Run spaces.cei.align_dataset --in_root {in_root} "
            f"--out_root {aligned_root} --target {args.target} first.")
    traj = np.load(aligned_npy)
    if traj.ndim != 2:
        raise SystemExit(f"{aligned_npy}: expected (T, D) qpos, got shape {traj.shape}")
    bind_pose_path, bind_pose = _load_bind_pose(
        args.target,
        Path(args.asset_root),
        trajectory_dim=traj.shape[1],
        override=Path(args.bind_pose) if args.bind_pose else None,
    )

    # --- 3. wire inputs into render_embodiment ---
    #
    # Every view shares ONE eval ``outpath``: the runner writes each view's frames to
    # ``<outpath>/<view>/``, which is what lets one deformation pass feed them all.
    # Each camera's ARTIFACTS still land in its own ``renders/<target>_<cam>/`` at the
    # end, so the tree (and everything keyed on it -- the orchestrator's resume probe,
    # the dashboard matrix, finalize) is unchanged.
    #
    # Frames go to pod-local scratch when asked and only the mp4s are copied back: the
    # PNGs are pure intermediates between the rasteriser and ffmpeg, so putting them on
    # a network mount costs two crossings each for no downstream benefit -- unless
    # something wants to re-read them, hence --keep_frames.
    scratch_root = args.frames_scratch or os.environ.get("SPACES_FRAMES_SCRATCH")
    tag = f"{rel.parent.name}_{args.target}_{'+'.join(cameras)}"
    tmp_staging = None
    if args.composite_only:
        # Nothing is rasterised, so there is no deform to share: read each camera's
        # frames back from where they were kept.
        out_dir = views[0]["final_dir"]
        if len(views) > 1:
            raise SystemExit("--composite_only takes one --camera at a time: it reuses frames "
                             "from that camera's own output dir, and there is no render to "
                             "share between cameras.")
    elif scratch_root:
        out_dir = (Path(scratch_root).expanduser() / tag).resolve()
        shutil.rmtree(out_dir, ignore_errors=True)
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[render_cei_episode] frames -> pod-local scratch {out_dir} "
              f"(mp4s copied to {', '.join(str(v['final_dir']) for v in views)})")
    elif len(views) > 1:
        # Several views need one shared outpath that is not any single camera's
        # output dir, or camera B's frames would land under camera A's.
        tmp_staging = tempfile.mkdtemp(prefix=f"spaces_render_{tag}_")
        out_dir = Path(tmp_staging)
        print(f"[render_cei_episode] {len(views)} views share the staging dir {out_dir} "
              f"(no --frames_scratch given); mp4s copied to each camera's own dir")
    else:
        out_dir = views[0]["final_dir"]

    cam_json = out_dir / "eval_camera_cei.json"
    _write_camera_configs(cam_json, views)
    render_views = ",".join(v["view"] for v in views)

    bind_npy = out_dir / "bind_pose.npy"
    np.save(bind_npy, bind_pose)
    traj_npy = out_dir / "trajectory.npy"
    np.save(traj_npy, traj.astype(np.float32))

    print(f"[render_cei_episode] episode={rel}")
    for v in views:
        print(f"[render_cei_episode] camera={v['camera']}  extrinsic={v['ext_json']}")
        print(f"[render_cei_episode]   K={np.array2string(v['K'], precision=4)}  "
              f"resolution={v['width']}x{v['height']}")
        print(f"[render_cei_episode]   T_cam_in_robot=\n{np.array2string(v['T_robot'], precision=4)}")
        print(f"[render_cei_episode]   T_camtoworld (scene frame)=\n"
              f"{np.array2string(v['T'], precision=4)}")
        print(f"[render_cei_episode]   -> {v['final_dir']}")
    print(f"[render_cei_episode]   bridge: {bridge_note}")
    print(f"[render_cei_episode] target={args.target}  trajectory={aligned_npy}  shape={traj.shape}")
    print(f"[render_cei_episode] FK bind pose={bind_pose_path}  shape={bind_pose.shape}")
    print(f"[render_cei_episode] output_dir={out_dir}  views={render_views}")
    print(f"[render_cei_episode] wrote eval camera -> {cam_json}")
    print(f"[render_cei_episode] wrote bind pose / trajectory copies under {out_dir}")

    # Hand off to render_embodiment with our overrides.
    #
    # We DELIBERATELY do not forward ``--export_video`` to render_embodiment:
    # RoboGS's video-export step does ``dst.symlink_to(src.resolve())``, which
    # trips a known CPython <=3.10.x ``UnboundLocalError: local variable 'b'
    # referenced before assignment`` in ``posixpath.realpath`` under certain
    # paths (e.g. CEI episode dirs containing ``HH:MM:SS``). Even when that
    # path is fine the frames are already on disk after eval, so we just run
    # ffmpeg ourselves below.
    forwarded = [
        "--case", args.target,
        "--robogs_root", str(args.robogs_root),
        "--python", args.python,
        "--output_dir", str(out_dir),
        "--bind_pose", str(bind_npy),
        "--trajectory", str(traj_npy),
        "--render_camera_source", "fixed",
        "--render_camera_config", str(cam_json),
        "--render_views", render_views,
    ]
    if args.dry_run:
        forwarded.append("--dry_run")
    # Anything past '--' lands in render_embodiment's extra (nargs="*") and is
    # forwarded verbatim to robogs/4drender.py.
    forwarded += ["--", "--render-output-frame", args.render_output_frame]

    # Re-compositing does not need the Gaussians re-rasterised. The robot frames and
    # their alpha sidecars are already on disk, and everything downstream of them
    # (video export, lightness match, composite) is cheap CPU work -- so a change to
    # the composite should not cost another full GPU render per (episode, camera).
    reuse = _collect_stage_frames(out_dir / views[0]["view"]) if args.composite_only else []
    _t_raster = 0.0            # stays 0 on the --composite_only reuse path
    if reuse:
        print(f"[render_cei_episode] --composite_only: reusing {len(reuse)} rendered "
              f"frame(s) under {out_dir / views[0]['view']}; skipping the RoboGS render")
        rc = 0
        saved = sys.argv
    else:
        if args.composite_only:
            print(f"[render_cei_episode] --composite_only: no frames under "
                  f"{out_dir / views[0]['view']} to reuse — rendering them first",
                  file=sys.stderr)
        saved = sys.argv
        sys.argv = ["render_embodiment.py", *forwarded]
        _t_raster = time.perf_counter()
        try:
            if getattr(args, "robogs_jobs_dir", None):
                from .robogs_worker import submit_render_job
                job = {
                    "render_camera_config": str(cam_json), "render_views": render_views,
                    "robot_joint_trajectory": str(traj_npy), "robot_initial_pose": str(bind_npy),
                    "render_output_frame": args.render_output_frame, "output_dir": str(out_dir),
                }
                print(f"[render_cei_episode] offloading render to resident worker "
                      f"(jobs_dir={args.robogs_jobs_dir})", flush=True)
                rc = 0 if args.dry_run else submit_render_job(
                    args.robogs_jobs_dir, job, tag=f"{rel.name}_{'+'.join(cameras)}")
            else:
                rc = render_embodiment.main()
        finally:
            sys.argv = saved
        _t_raster = time.perf_counter() - _t_raster
    if rc != 0 or args.dry_run:
        if tmp_staging:
            shutil.rmtree(tmp_staging, ignore_errors=True)
        return rc

    # --- 4. per camera: assemble its video, composite it, deliver it ---
    _t_export = _t_comp = _t_copy = 0.0
    n_frames = 1
    for v in views:
        view, camera = v["view"], v["camera"]
        _t = time.perf_counter()
        if args.export_video:
            _export_videos(out_dir, view, fps=args.export_video_fps)
        _t_export += time.perf_counter() - _t
        _t = time.perf_counter()
        if args.composite:
            _composite_over_inpainted(
                episode_rel=rel,
                camera=camera,
                out_dir=out_dir,
                view=view,
                out_mp4=out_dir / _composite_name(camera, len(views)),
                inpainted_root=Path(args.inpainted_root).expanduser().resolve(),
                inpainted_mp4=(Path(args.inpainted_mp4).expanduser().resolve()
                               if args.inpainted_mp4 else None),
                fps=args.export_video_fps,
                mask_source=args.mask_source,
                mask_threshold=args.mask_threshold,
                mask_hard=args.mask_hard,
                mask_dilate=args.mask_dilate,
                target=args.target,
                aligned_npy=aligned_npy,
                ext_json=v["ext_json"],
                device=args.device if hasattr(args, "device") else "cuda",
                source_mp4=in_root / rel.parent / f"{camera}.mp4",
                mask_root=(Path(args.mask_root).expanduser().resolve() if args.mask_root
                           else Path(args.inpainted_root).expanduser().resolve()),
                relight=args.relight,
                relight_mode=args.relight_mode,
                relight_percentile=args.relight_percentile,
                relight_clamp=args.relight_clamp,
                relight_frames=args.relight_frames,
                relight_reference=args.relight_reference,
                relight_fit=args.relight_fit,
            )
        _t_comp += time.perf_counter() - _t
        # Count frames BEFORE the staging dir is removed, or the timing line reports
        # "1 frames, 0.0 fps" -- the count is the denominator of the fps figure.
        n_frames = len(sorted((out_dir / view).glob("*.png"))) // 2 or n_frames
        if out_dir != v["final_dir"]:
            _t = time.perf_counter()
            n_copied = _deliver_view_artifacts(
                out_dir, v["final_dir"], view, camera, len(views),
                keep_frames=args.keep_frames)
            _t_copy += time.perf_counter() - _t
            print(f"[render_cei_episode] {camera}: copied {n_copied} artifact(s) from "
                  f"staging to {v['final_dir']}"
                  + ("" if args.keep_frames else "; frames discarded (--keep_frames to keep)"))
    if out_dir != views[0]["final_dir"]:
        shutil.rmtree(out_dir, ignore_errors=True)
    if tmp_staging:
        shutil.rmtree(tmp_staging, ignore_errors=True)
    # Where a render's time ACTUALLY goes. Needed because "the GPU looks idle" has
    # several possible causes that call for opposite fixes: rasterisation is GPU
    # work, but writing ~2 PNGs per frame to a shared volume and reading them back
    # for ffmpeg is I/O, and PNG encode is CPU. Measured locally on 316 frames the
    # CPU/encode half is only ~4.8 s of ~34 s, while the same work takes ~130 s on
    # the cluster -- a gap this line attributes rather than leaving to inference.
    #
    # ``raster`` covers EVERY view in one deformation pass, so with two cameras the
    # per-view cost it reports is already the amortised one.
    total = _t_raster + _t_export + _t_comp + _t_copy
    n_out = n_frames * len(views)
    print(f"[render_cei_episode] timing: raster={_t_raster:.1f}s "
          f"export={_t_export:.1f}s composite={_t_comp:.1f}s "
          f"copy={_t_copy:.1f}s total={total:.1f}s "
          f"({n_frames} frames x {len(views)} view(s) = {n_out}, "
          f"{n_out / max(total, 1e-6):.1f} fps; "
          f"raster {100 * _t_raster / max(total, 1e-6):.0f}% of the job)", flush=True)
    return 0


def _composite_name(camera: str, n_views: int) -> str:
    """Composite filename inside the staging dir.

    A single camera keeps ``composite_over_inpainted.mp4`` — the name the
    orchestrator's resume probe, the dashboard and finalize all read — because for
    one camera the staging dir may *be* the output dir. Several cameras share one
    staging dir, so each needs its own name there; the copy-back renames it to the
    canonical one in that camera's own output dir.
    """
    return "composite_over_inpainted.mp4" if n_views == 1 else f"composite_{camera}.mp4"


def _deliver_view_artifacts(out_dir: Path, final_dir: Path, view: str, camera: str,
                            n_views: int, *, keep_frames: bool) -> int:
    """Copy ONE view's artifacts from the shared staging dir into its own output dir.

    Per-view artifacts are name-qualified (``videos/cei_<cam>_*.mp4``, the frame
    subdir ``cei_<cam>/``) so several views can stage side by side; the composite is
    renamed to ``composite_over_inpainted.mp4``, which is the name every consumer
    keys on. The shared inputs (camera config, bind pose, trajectory) are copied to
    each camera's dir so a render stays self-describing on its own.
    """
    n = 0

    def _cp(src: Path, dst: Path) -> None:
        nonlocal n
        if not src.is_file():
            return
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        n += 1

    for src in sorted((out_dir / "videos").glob(f"{view}_*.mp4")):
        _cp(src, final_dir / "videos" / src.name)
    _cp(out_dir / _composite_name(camera, n_views),
        final_dir / "composite_over_inpainted.mp4")
    for name in ("eval_camera_cei.json", "bind_pose.npy", "trajectory.npy"):
        _cp(out_dir / name, final_dir / name)
    if keep_frames:
        for src in sorted((out_dir / view).glob("*.png")):
            _cp(src, final_dir / view / src.name)
    return n


def _export_videos(out_dir: Path, view: str, *, fps: int) -> None:
    """ffmpeg-assemble per-view PNG sequences into mp4s under ``videos/``.

    RoboGS's own export step crashes inside ``Path.resolve`` on certain paths
    (CPython <=3.10.x bug in ``posixpath.realpath`` with paths containing
    ``:``). We assemble from the already-written frames instead.
    """
    import re
    import shutil
    import subprocess

    if shutil.which("ffmpeg") is None:
        print("[render_cei_episode] WARNING: ffmpeg not in PATH; skipping video export.",
              file=sys.stderr)
        return

    view_dir = out_dir / view
    if not view_dir.is_dir():
        print(f"[render_cei_episode] WARNING: no rendered frames at {view_dir}; "
              f"skipping video export.", file=sys.stderr)
        return

    # Group frames by their <phase> prefix, e.g. "deform_robot_step000.png".
    pattern = re.compile(r"^(?P<phase>.+)_step(?P<idx>\d+)\.png$")
    phases: dict[str, list[tuple[int, Path]]] = {}
    for p in sorted(view_dir.glob("*.png")):
        m = pattern.match(p.name)
        if m:
            phases.setdefault(m["phase"], []).append((int(m["idx"]), p))
    if not phases:
        print(f"[render_cei_episode] WARNING: no frames matching '*_step%03d.png' under {view_dir}",
              file=sys.stderr)
        return

    videos_dir = out_dir / "videos"
    videos_dir.mkdir(parents=True, exist_ok=True)
    for phase, frames in phases.items():
        frames.sort(key=lambda kv: kv[0])
        # ffmpeg image2 sequence reader needs contiguous %0Nd numbering. The
        # frames already follow that, so we can use a direct -i pattern.
        any_name = frames[0][1].name
        width = len(any_name.rsplit("_step", 1)[1].split(".png")[0])
        in_pattern = str(view_dir / f"{phase}_step%0{width}d.png")
        out_mp4 = videos_dir / f"{view}_{phase}.mp4"
        cmd = [
            "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
            "-framerate", str(fps),
            "-start_number", str(frames[0][0]),
            "-i", in_pattern,
            "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            "-threads", str(_cpu_budget()),
            str(out_mp4),
        ]
        print(f"[render_cei_episode] ffmpeg: {len(frames)} frames -> {out_mp4}")
        subprocess.run(cmd, check=True)


def _mask_from_alpha_sidecar(robot_frame: Path, hard: bool, threshold: int) -> np.ndarray | None:
    """Read the `<frame>_alpha.png` sidecar written by RoboGS's rasterizer.

    Returns a float32 alpha map in ``[0, 1]`` (H, W). Returns ``None`` if the
    sidecar isn't found, so callers can fall back."""
    import cv2

    stem = robot_frame.stem  # e.g. "deform_robot_step000"
    sidecar = robot_frame.with_name(f"{stem}_alpha{robot_frame.suffix}")
    if not sidecar.is_file():
        return None
    a = cv2.imread(str(sidecar), cv2.IMREAD_UNCHANGED)
    if a is None:
        return None
    if a.ndim == 3:
        a = a[..., 0]
    a = a.astype(np.float32) / 255.0
    if hard:
        a = (a > (threshold / 255.0)).astype(np.float32)
    return a


def _mask_from_luminance(robot_bgr: np.ndarray, hard: bool, threshold: int) -> np.ndarray:
    """Legacy mask: threshold on max(R, G, B) of the rendered PNG."""
    lum = robot_bgr.max(axis=2).astype(np.int32)
    if hard:
        return (lum > threshold).astype(np.float32)
    return np.clip((lum - threshold) / max(1, 20), 0.0, 1.0).astype(np.float32)


def _build_urdf_mask_renderer(target: str, ext_json: Path, aligned_npy: Path,
                              width: int, height: int, device: str):
    """Build a closure that, given a frame index, returns a (H, W) binary URDF
    silhouette mask of the target embodiment (debug path for --mask_source urdf).

    Uses:
      * ``spaces.cei.embodiments.embodiment_params`` to load the target MJCF.
      * ``MujocoRobotModel.get_surface_points()`` for a dense point cloud
        of the posed robot per frame (n_surface_points=8000).
      * The fitter's ``T_cam_in_urdf_root`` (already in the correct URDF frame).
      * ``spaces.extrinsic.renderer.splat_points_hard`` to rasterise into a mask.

    Intrinsics: uses a pinhole with fx/fy = max(width, height) and principal
    point at the image centre. This is a *debug* renderer — its purpose is to
    sanity-check the alpha mask, not to be pixel-accurate.
    """
    import torch
    from spaces.cei.embodiments import embodiment_params
    from spaces.cei.mujoco_robot_model import MujocoRobotModel
    from spaces.extrinsic.renderer import splat_points_hard

    model = MujocoRobotModel(
        **embodiment_params(target, n_surface_points=8000),
        device=device,
    )
    traj = np.load(aligned_npy).astype(np.float32)
    T = _read_extrinsic(ext_json)
    R = torch.tensor(T[:3, :3], dtype=torch.float32, device=device)
    t = torch.tensor(T[:3, 3], dtype=torch.float32, device=device)
    fx = fy = float(max(width, height))
    cx, cy = width / 2.0, height / 2.0

    @torch.no_grad()
    def mask_for(i: int) -> np.ndarray:
        q = traj[min(i, len(traj) - 1)]
        model.set_parameters(torch.tensor(q, dtype=torch.float32, device=device).reshape(1, -1))
        p_world = model.get_surface_points()[0]  # (N, 3) in URDF/robot frame
        # Project via T_cam_in_urdf_root: p_cam = R^T @ (p_world - t)
        p_cam = (p_world - t) @ R  # (N, 3) — because rowvec @ R == R^T @ colvec
        z = p_cam[:, 2]
        in_front = (z > 1e-4)
        u = fx * p_cam[:, 0] / torch.clamp(z, min=1e-4) + cx
        v = fy * p_cam[:, 1] / torch.clamp(z, min=1e-4) + cy
        uv = torch.stack([u, v], dim=-1).cpu().numpy()
        return splat_points_hard(uv, in_front.cpu().numpy(), height, width, dilate_radius=2)

    return mask_for


def _luma_bgr(img: np.ndarray) -> np.ndarray:
    """Rec.601 luma from a BGR image."""
    return (0.114 * img[..., 0].astype(np.float32)
            + 0.587 * img[..., 1].astype(np.float32)
            + 0.299 * img[..., 2].astype(np.float32))


# ── CPU budget ────────────────────────────────────────────────────────────────
# A render is mostly NOT GPU work: rasterising a few hundred 640x480 frames on a
# modern card is fast, while decoding the PNGs, blending each frame in Python and
# H.264-encoding the result is heavy CPU. That balance is what makes the GPU look
# idle -- and it is why running many renders per GPU backfires unless their CPU use
# is bounded: measured on 8x H200 nodes with 20 CPUs (2.5 per GPU), going from 1 to
# 8 renders per GPU TRIPLED per-job latency (129 s -> 393 s median) for only ~2x
# throughput, because each job's ffmpeg and OpenCV both default to "use every core"
# and 64 processes then fight over 20 of them.
#
# So each render takes a fair share instead of assuming it owns the machine.
# So each render takes a fair share instead of assuming it owns the machine.
# The container-aware core detection and the divide-by-concurrency budget are
# shared with spaces.inpainting.propainter_pipeline -- see spaces.cpu_budget for why
# (os.cpu_count() reports the HOST's CPUs, which is wildly wrong inside a
# container, and this stage independently discovered the same bug that motivated
# extracting the shared module).
_usable_cores = usable_cores

# libx264 warns above this and gains little; more threads also cost memory per job.
_MAX_ENCODER_THREADS = 16


def _cpu_budget() -> int:
    """Threads this render may use: usable cores / renders-per-node, at least 1.

    ``SPACES_RENDER_THREADS`` overrides. The divisor comes from the concurrency the
    orchestrator was told to run (``SPACES_RENDER_CONCURRENCY``, exported per job), so
    the budget tracks the actual oversubscription rather than a guess.

    A render is mostly NOT GPU work -- decoding PNGs, blending each frame in Python
    and H.264-encoding is heavy CPU -- so on nodes with 2.5 CPUs per GPU each render
    has to take a fair share instead of assuming it owns the machine."""
    return thread_budget("SPACES_RENDER_CONCURRENCY", override_env="SPACES_RENDER_THREADS",
                         max_threads=_MAX_ENCODER_THREADS)


def _relight_gain(
    *,
    source_mp4: Path,
    mask_dir: Path,
    robot_frames: list[Path],
    n_frames: int,
    percentile: float,
    clamp: float,
    mode: str,
    mask_threshold: int,
    size: tuple[int, int],
    reference: str = "robot",
    fit: str = "meanstd",
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Gain that brings the rendered robot's lightness to the *real* robot's.

    The Gaussian robot was captured under its own studio lighting, while the
    scene it is composited into has its own exposure and white balance, so the
    render tends to read as pasted on. The fix is a photometric gain measured
    against ground truth that is actually in frame: the pixels the *source*
    robot occupied, taken from the pre-inpainting video under its SAM3 mask.

    The reference is the WHOLE SAM3 mask and the subject is the WHOLE render alpha.
    Both only need to be robot; they do not need to be the same pixels. Using the
    intersection instead discarded a third of the reference (it covers 70% of the mask
    and 50% of the alpha) and what it discarded was systematic — the silhouettes agree
    over the arm and diverge over the hand, so the intersection is biased towards the
    part the two embodiments share and away from the part where a brightness error
    actually shows. The price is that the full mask retains DROID's mounting rail and
    operator; measured on one episode that shifts the reference median luma by 3.8
    levels (92.5 vs 96.2) and leaves the spread unchanged.

    One gain for the whole clip, the median over ``n_frames`` samples, because the
    mismatch is a property of the two captures and not of the moment. A per-frame
    gain would flicker and would also flatten the genuine shading changes as the
    arm swings through the scene's light — the opposite of realistic.

    Estimated and applied in the same display space: scaling linear light by ``g``
    is exactly scaling gamma-encoded values by ``g**(1/2.2)``, so working in the
    encoded space throughout makes the percentile match exact in the space the
    viewer actually sees, with no gamma round trip.

    Returns ``(gain, offset)``, each per-channel of shape ``(3,)`` (BGR), or
    ``None`` when there is nothing reliable to measure. ``offset`` is zero for
    ``fit="percentile"``.

    **Why these defaults.** Scored over **100 (episode, camera, target) cases** -- and
    note the sweep predates the region change above, so it justifies ``robot`` over
    ``scene`` and ``meanstd`` over ``percentile``, which are choices the region does not
    interact with, but its absolute error figures were measured on the intersection.
    Re-run the relighting sweep to refresh them --
    5 targets x 2 cameras x 10 episodes, refit per case, fitted and scored on
    disjoint frames -- by mean |error| across
    p10/p50/p90 of the robot-region luma against the real robot:

    ==================  ====  ======  =====  =========  =======
    strategy            mean  median    p90  mean gain  best in
    ==================  ====  ======  =====  =========  =======
    none                53.2    54.6   75.4      1.000    3/100
    scene p50           48.3    42.4   78.1      0.663    1/100
    robot p50           33.9    34.2   48.9      0.616    2/100
    robot p90           35.2    34.3   53.5      0.841   11/100
    robot meanstd       22.9    21.1   34.8      1.251   83/100
    ==================  ====  ======  =====  =========  =======

    ``scene`` matches the render's lightness to the ROOM's, which nothing physical
    requires, and it is not merely weak: its worst case (140.4) is worse than
    applying no correction at all (111.7), because when the room and the robot
    disagree it drives the render the wrong way. ``robot`` -- the pixels the real
    robot occupied, i.e. the thing being replaced -- beat it on every target.

    ``meanstd`` wins because a single percentile can sit exactly on the reference
    median while the contrast is still wrong; matching mean AND spread fixes both.

    The albedo objection to ``robot`` is real -- a white LEAP hand has no reason to
    share a brightness with the black Robotiq gripper it replaces -- and this is
    what the per-target breakdown was for: it did NOT invert on the paler hands
    (``meanstd`` mean |error| 20.3-26.7 across all five targets), so albedo does not
    dominate at this scale.
    """
    import cv2
    from spaces.extrinsic.mask_io import mask_files

    if not source_mp4.is_file():
        print(f"[relight] SKIP: source video not found at {source_mp4}", file=sys.stderr)
        return None
    if not mask_dir.is_dir():
        print(f"[relight] SKIP: SAM3 masks not found at {mask_dir}", file=sys.stderr)
        return None
    masks = mask_files(mask_dir)
    if not masks:
        print(f"[relight] SKIP: no mask PNGs under {mask_dir}", file=sys.stderr)
        return None

    cap = cv2.VideoCapture(str(source_mp4))
    if not cap.isOpened():
        print(f"[relight] SKIP: could not open {source_mp4}", file=sys.stderr)
        return None

    w, h = size
    n = min(len(masks), len(robot_frames), int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0) or 10 ** 9)
    if n <= 0:
        cap.release()
        return None
    idxs = np.unique(np.linspace(0, n - 1, min(n_frames, n)).round().astype(int))

    MIN_PX = 200           # below this the statistic is noise, not a measurement
    ratios: list[np.ndarray] = []
    offsets: list[np.ndarray] = []
    refs: list[np.ndarray] = []
    subs: list[np.ndarray] = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, src = cap.read()
        if not ok or src is None:
            continue
        robot = cv2.imread(str(robot_frames[i]), cv2.IMREAD_COLOR)
        if robot is None:
            continue
        alpha = _mask_from_alpha_sidecar(robot_frames[i], hard=False, threshold=0)
        if alpha is None:
            alpha = _mask_from_luminance(robot, hard=False, threshold=mask_threshold)
        m = cv2.imread(str(masks[i]), cv2.IMREAD_GRAYSCALE)
        if m is None:
            continue

        if src.shape[1] != w or src.shape[0] != h:
            src = cv2.resize(src, (w, h), interpolation=cv2.INTER_AREA)
        if robot.shape[1] != w or robot.shape[0] != h:
            robot = cv2.resize(robot, (w, h), interpolation=cv2.INTER_AREA)
        if alpha.shape != (h, w):
            alpha = cv2.resize(alpha, (w, h), interpolation=cv2.INTER_LINEAR)
        if m.shape != (h, w):
            m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)

        sub_sel = (alpha > 0.5)                       # the rendered robot's own pixels
        if reference == "robot":
            # The pixels the REAL robot occupied -- the WHOLE SAM3 mask, not its
            # intersection with the render's alpha.
            #
            # Both statistics only have to be robot; they do not have to be the SAME
            # pixels. Requiring that intersected away a third of the reference (measured:
            # the intersection covers 70 % of the SAM3 mask and 50 % of the render alpha),
            # and what it removed was systematic rather than random -- the two silhouettes
            # agree over the arm and diverge over the hand, so the discarded part is
            # exactly where the embodiments differ most and where a brightness error is
            # most visible.
            #
            # The cost is that the full mask keeps DROID's mounting rail and operator,
            # which are not robot. Measured on one episode that is small: reference median
            # luma 92.5 over the full mask against 96.2 over the intersection, a 3.8-level
            # shift, with the spread essentially unchanged (57.7 vs 56.5), moving the
            # meanstd fit from gain 0.945 / offset -25.3 to 0.965 / -31.6.
            #
            # Still an ALBEDO statistic either way: a black Robotiq gripper and a white
            # LEAP hand have no reason to share a brightness. The per-target sweep below is
            # the check on that, and it held.
            ref_sel = (m > 127)
        else:
            # The SCENE the robot has to sit in: everything OUTSIDE the robot mask.
            # This is an ILLUMINATION statistic -- independent of either robot's
            # colour, and stable across embodiments, which is what "does it look like
            # it belongs in this room" actually depends on.
            ref_sel = (m <= 127)
        if int(ref_sel.sum()) < MIN_PX or int(sub_sel.sum()) < MIN_PX:
            continue
        if mode == "rgb":
            ref = np.percentile(src[ref_sel].astype(np.float32), percentile, axis=0)
            sub = np.percentile(robot[sub_sel].astype(np.float32), percentile, axis=0)
            ref_sd = np.std(src[ref_sel].astype(np.float32), axis=0)
            sub_sd = np.std(robot[sub_sel].astype(np.float32), axis=0)
            ref_mu = np.mean(src[ref_sel].astype(np.float32), axis=0)
            sub_mu = np.mean(robot[sub_sel].astype(np.float32), axis=0)
        else:
            ref = np.repeat(np.percentile(_luma_bgr(src)[ref_sel], percentile), 3)
            sub = np.repeat(np.percentile(_luma_bgr(robot)[sub_sel], percentile), 3)
            ref_sd = np.repeat(np.std(_luma_bgr(src)[ref_sel]), 3)
            sub_sd = np.repeat(np.std(_luma_bgr(robot)[sub_sel]), 3)
            ref_mu = np.repeat(np.mean(_luma_bgr(src)[ref_sel]), 3)
            sub_mu = np.repeat(np.mean(_luma_bgr(robot)[sub_sel]), 3)
        if np.any(sub < 1.0):          # a black render cannot be scaled into light
            continue
        if fit == "meanstd":
            # Match the whole distribution, not one point on it: g scales spread,
            # o places the mean. A single percentile can sit exactly on the
            # reference median while the contrast is still wrong (measured: robot
            # p50 lands the median within 2 but leaves p10 +18 and p90 -15).
            #
            # Spread can only be matched if there IS spread. A near-flat region
            # (a tiny sliver of robot, a uniformly lit block) drives g towards 0,
            # which would black the robot out entirely, so fall back to the
            # percentile ratio for that sample rather than trusting the ratio of
            # two numbers that are both noise.
            if np.any(sub_sd < 1.0) or np.any(ref_sd < 1.0):
                ratios.append(ref / sub)
                offsets.append(np.zeros(3, dtype=np.float32))
            else:
                g = ref_sd / sub_sd
                ratios.append(g)
                offsets.append(ref_mu - g * sub_mu)
        else:
            ratios.append(ref / sub)
            offsets.append(np.zeros(3, dtype=np.float32))
        refs.append(ref)
        subs.append(sub)
    cap.release()

    if not ratios:
        print("[relight] SKIP: the source mask and the render never overlapped enough "
              "to measure (is this the right camera?)", file=sys.stderr)
        return None
    gain = np.median(np.stack(ratios), axis=0)
    offset = np.median(np.stack(offsets), axis=0)
    lo, hi = 1.0 / clamp, clamp
    clipped = np.clip(gain, lo, hi)
    if not np.allclose(clipped, gain):
        # Say what the clamp COSTS, not just that it fired. A Gaussian capture much
        # darker than the scene needs a large gain, and silently truncating it leaves
        # the robot visibly dark -- the symptom is indistinguishable from "relight
        # does not work", so the remedy has to be in the message.
        worst = float(np.max(gain / np.maximum(clipped, 1e-6)))
        need = (float(np.max(gain)) if np.max(gain) > hi
                else 1.0 / max(float(np.min(gain)), 1e-6))
        print(f"[relight] gain {np.round(gain, 3)} CLAMPED to [{lo:.2f}, {hi:.2f}]: the "
              f"composite will stay ~{(1 - 1/worst)*100:.0f}% off the reference "
              f"brightness.\n[relight]   pass --relight_clamp {need:.1f} (or more) to "
              f"apply it fully, or --relight_percentile 90 if the reference region is "
              f"contaminated by dark background inside the SAM3 mask.", file=sys.stderr)
    if float(np.min(offset)) < -1.0:
        # A negative offset drives everything below -o/g to pure black, so unlike a
        # pure gain this one can destroy shadow detail. Say how much of the robot
        # that is, so it is a judgement rather than a surprise.
        crush = float(np.max(-offset / np.maximum(clipped, 1e-6)))
        print(f"[relight] offset {np.round(offset, 1)}: render values below "
              f"~{crush:.0f}/255 will clip to black (a pure gain cannot do this — "
              f"use --relight_fit percentile if shadow detail matters more than "
              f"matching contrast).", file=sys.stderr)
    med_ref = float(np.median([r[0] for r in refs])) if refs else 0.0
    med_sub = float(np.median([r[0] for r in subs])) if subs else 0.0
    achieved = med_sub * float(clipped[0]) + float(offset[0])
    what = "scene" if reference != "robot" else "real robot"
    print(f"[relight] ref={reference} fit={fit} mode={mode} p{percentile:g} over "
          f"{len(ratios)} frame(s): gain(BGR)={np.round(clipped, 3)} "
          f"offset(BGR)={np.round(offset, 1)}  "
          f"[{what} {med_ref:.0f} vs render {med_sub:.0f} -> {achieved:.0f}]")
    return clipped.astype(np.float32), offset.astype(np.float32)


def _apply_gain(img: np.ndarray, gain: np.ndarray,
                offset: Optional[np.ndarray] = None) -> np.ndarray:
    """Per-channel ``gain * x + offset`` via a 256-entry LUT (uint8 in, uint8 out)."""
    import cv2

    off = np.zeros(3, dtype=np.float32) if offset is None else offset
    lut = np.clip(np.arange(256, dtype=np.float32)[None, :] * gain[:, None]
                  + off[:, None], 0, 255).astype(np.uint8)       # (3, 256)
    return cv2.merge([cv2.LUT(img[..., c], lut[c]) for c in range(3)])


def _compose(bg: np.ndarray, robot_bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    import cv2

    if robot_bgr.shape[:2] != bg.shape[:2]:
        robot_bgr = cv2.resize(robot_bgr, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_AREA)
    if alpha.shape != bg.shape[:2]:
        alpha = cv2.resize(alpha, (bg.shape[1], bg.shape[0]), interpolation=cv2.INTER_LINEAR)
    a = alpha[..., None]
    return (bg.astype(np.float32) * (1 - a) + robot_bgr.astype(np.float32) * a).clip(0, 255).astype(np.uint8)


def _composite_over_inpainted(
    *,
    episode_rel: Path,
    camera: str,
    out_dir: Path,
    view: str,
    out_mp4: Optional[Path] = None,
    inpainted_root: Path,
    inpainted_mp4: Optional[Path] = None,
    fps: int,
    mask_source: str,
    mask_threshold: int,
    mask_hard: bool,
    mask_dilate: int,
    target: str,
    aligned_npy: Path,
    ext_json: Path,
    device: str = "cuda",
    source_mp4: Optional[Path] = None,
    mask_root: Optional[Path] = None,
    relight: bool = True,
    relight_mode: str = "luma",
    relight_percentile: float = 50.0,
    relight_clamp: float = 5.0,
    relight_frames: int = 24,
    relight_reference: str = "robot",
    relight_fit: str = "meanstd",
) -> None:
    """Composite the RoboGS render over the inpainted background mp4 using a
    per-frame foreground mask. Skips (with a warning) if the inpainted mp4
    doesn't exist."""
    import cv2
    import subprocess

    if inpainted_mp4 is not None:
        bg_mp4 = Path(inpainted_mp4)
    else:
        bg_mp4 = layout.inpaint_mp4(inpainted_root, episode_rel.parent, camera)
    if not bg_mp4.is_file():
        print(f"[composite] SKIP: inpainted mp4 not found at {bg_mp4}", file=sys.stderr)
        print(f"[composite] Run spaces.inpainting.inpainting for --camera {camera} first "
              f"if you want the composite.", file=sys.stderr)
        return

    view_dir = out_dir / view
    if not view_dir.is_dir():
        print(f"[composite] SKIP: rendered frames not found at {view_dir}", file=sys.stderr)
        return
    robot_frames = _collect_stage_frames(view_dir)
    if not robot_frames:
        print(f"[composite] SKIP: no *_step%0Nd.png frames under {view_dir}", file=sys.stderr)
        return

    cap = cv2.VideoCapture(str(bg_mp4))
    if not cap.isOpened():
        print(f"[composite] SKIP: could not open {bg_mp4}", file=sys.stderr)
        return
    fps_bg = float(cap.get(cv2.CAP_PROP_FPS) or fps)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_bg = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    n = min(n_bg, len(robot_frames))
    fps_out = fps or fps_bg or 30

    # Fall back if the requested source can't be provided.
    effective_source = mask_source
    if mask_source == "alpha":
        if _mask_from_alpha_sidecar(robot_frames[0], hard=False, threshold=0) is None:
            print("[composite] alpha sidecar not found (RoboGS render was written before the "
                  "runner patch); falling back to --mask_source luminance.", file=sys.stderr)
            effective_source = "luminance"

    urdf_mask_for = None
    if effective_source == "urdf":
        print("[composite] building URDF silhouette renderer (debug path)...")
        try:
            urdf_mask_for = _build_urdf_mask_renderer(
                target=target, ext_json=ext_json, aligned_npy=aligned_npy,
                width=w, height=h, device=device,
            )
        except Exception as e:
            print(f"[composite] URDF mask setup failed: {e}; falling back to luminance.",
                  file=sys.stderr)
            effective_source = "luminance"

    kernel = None
    if mask_dilate > 0:
        k = 2 * mask_dilate + 1
        kernel = np.ones((k, k), dtype=np.uint8)

    gain = offset = None
    if relight:
        if source_mp4 is None or mask_root is None:
            print("[relight] SKIP: no source video / mask root passed", file=sys.stderr)
        else:
            _fitted = _relight_gain(
                source_mp4=Path(source_mp4),
                mask_dir=layout.mask_dir(Path(mask_root), episode_rel.parent, camera),
                robot_frames=robot_frames, n_frames=relight_frames,
                percentile=relight_percentile, clamp=relight_clamp,
                mode=relight_mode, mask_threshold=mask_threshold, size=(w, h),
                reference=relight_reference, fit=relight_fit,
            )
            if _fitted is not None:
                gain, offset = _fitted
        if gain is None:
            print("[relight] compositing without a lightness correction", file=sys.stderr)

    print(f"[composite] background: {bg_mp4}  {w}x{h}  fps={fps_bg:.2f}  frames={n_bg}")
    print(f"[composite] robot:      {view_dir}  frames={len(robot_frames)}")
    if n_bg != len(robot_frames):
        print(f"[composite] frame counts differ; using min={n}")
    print(f"[composite] mask_source={effective_source} "
          f"hard={mask_hard} threshold={mask_threshold} dilate={mask_dilate}")
    out_mp4 = Path(out_mp4) if out_mp4 is not None else out_dir / "composite_over_inpainted.mp4"
    print(f"[composite] output:     {out_mp4}  fps={fps_out}")

    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
        "-r", str(fps_out), "-i", "-",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        "-threads", str(_cpu_budget()),
        str(out_mp4),
    ]
    # OpenCV also defaults to every core, and the composite loop below is per-frame
    # imread/blend -- so without this the two libraries oversubscribe independently.
    cv2.setNumThreads(_cpu_budget())
    print(f"[composite] cpu budget: {_cpu_budget()} thread(s) for ffmpeg and OpenCV")
    ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    try:
        for i in range(n):
            ok, bg = cap.read()
            if not ok:
                break
            robot = cv2.imread(str(robot_frames[i]), cv2.IMREAD_COLOR)
            if robot is None:
                print(f"[composite] WARNING: could not read {robot_frames[i]}; skipping frame {i}",
                      file=sys.stderr)
                continue

            if effective_source == "alpha":
                alpha = _mask_from_alpha_sidecar(robot_frames[i], hard=mask_hard,
                                                 threshold=mask_threshold)
                if alpha is None:
                    alpha = _mask_from_luminance(robot, hard=mask_hard, threshold=mask_threshold)
            elif effective_source == "urdf":
                alpha = urdf_mask_for(i).astype(np.float32)
            else:  # luminance
                alpha = _mask_from_luminance(robot, hard=mask_hard, threshold=mask_threshold)

            if kernel is not None:
                bin_ = (alpha > 0.5).astype(np.uint8)
                bin_ = cv2.dilate(bin_, kernel, iterations=1)
                alpha = bin_.astype(np.float32)

            if gain is not None:
                robot = _apply_gain(robot, gain, offset)
            out = _compose(bg, robot, alpha)
            ff.stdin.write(out.tobytes())
            if (i + 1) % 50 == 0 or i == n - 1:
                print(f"[composite]  frame {i + 1}/{n}", flush=True)
    finally:
        cap.release()
        if ff.stdin:
            ff.stdin.close()
        ff.wait()
    print(f"[composite] wrote {out_mp4}")


def _collect_stage_frames(view_dir: Path) -> list[Path]:
    """Group ``<phase>_step%0Nd.png`` in ``view_dir`` and return the biggest
    phase's frames in step order (typically 'deform_robot')."""
    import re
    from collections import Counter

    pat = re.compile(r"^(?P<phase>.+)_step(?P<idx>\d+)\.png$")
    rows = []
    for p in sorted(view_dir.glob("*.png")):
        m = pat.match(p.name)
        if m:
            rows.append((m["phase"], int(m["idx"]), p))
    if not rows:
        return []
    phase = Counter(r[0] for r in rows).most_common(1)[0][0]
    return [p for ph, _, p in sorted((r for r in rows if r[0] == phase), key=lambda r: r[1])]


if __name__ == "__main__":
    raise SystemExit(main())
