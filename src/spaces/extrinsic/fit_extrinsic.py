#!/usr/bin/env python3
"""
Command-line entry for the silhouette extrinsic **finetuner**.

One mode only: refine a hand-picked warm start (``--init_T_json``, normally the
PnP pose saved by ``spaces.extrinsic.gui_web``) with local CMA-ES on silhouette
IoU. Automatic cold-start search was removed — see :mod:`spaces.extrinsic.fit`.

Example
-------
::

    python -m spaces.extrinsic.fit_extrinsic \\
        --urdf      assets/franka_robotiq/mjcf/urdf/franka_robotiq.urdf \\
        --joints    <warmstart_dir>/joints.npy \\
        --joint_names_json <warmstart_dir>/joint_names.json \\
        --intrinsics <warmstart_dir>/intrinsics.json \\
        --masks_dir  <masks_dir> \\
        --init_T_json <warmstart_dir>/init_extrinsic.json \\
        --output     <warmstart_dir>/extrinsic.json

``<warmstart_dir>`` is the folder ``spaces.extrinsic.gui_web`` saves a warm start to; it prints
this command when it saves.

Outputs a JSON file with the fitted ``T_cam_in_urdf_root`` (4×4),
intrinsics it was fit against, and convergence metadata.
"""

from __future__ import annotations

# Pin numeric libraries to a single thread before numpy/torch are imported. The
# fitter is single-threaded and its heavy work is a batched cv2/numpy scatter-IoU
# (not BLAS-bound), so multi-threaded BLAS/OpenMP would only add scheduling overhead
# and non-deterministic timing. ``setdefault`` lets a caller override if desired.
import os as _os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    _os.environ.setdefault(_v, "1")

import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

from spaces.config import apply_config

from .camera import Intrinsics
from .fit import RefineConfig, fit_extrinsic
from .frame_selector import select_informative_frames
from .urdf_loader import parse_urdf, summarize


def _load_joints(path: str) -> np.ndarray:
    """Accept .npy (N, J) or .json (list of frames with joint vectors)."""
    if path.endswith(".npy"):
        arr = np.load(path)
    elif path.endswith(".json"):
        with open(path, "r") as f:
            data = json.load(f)
        rows = []
        for frame in data.get("frames", data.get("data", data)):
            if isinstance(frame, dict):
                # Heuristic: look for a "joints" / "q" / "follow_right_gripper" key.
                for k in ("joints", "q", "follow_right_gripper",
                          "follow_left_gripper"):
                    if k in frame:
                        rows.append(frame[k])
                        break
                else:
                    raise ValueError(
                        f"Frame {frame!r} has no recognised joint key."
                    )
            else:
                rows.append(frame)
        arr = np.asarray(rows, dtype=np.float32)
    else:
        raise ValueError(f"Unsupported joints format: {path}")
    return np.asarray(arr, dtype=np.float32)


def _load_masks(masks_dir: str) -> list[np.ndarray]:
    files = sorted(f for f in os.listdir(masks_dir) if f.endswith(".png"))
    # Concurrent: the cost is per-file latency, which dominates on a network mount
    # (see spaces.extrinsic.mask_io). Unlike that helper this path treats an
    # unreadable mask as fatal, so check the count rather than dropping silently.
    from spaces.extrinsic.mask_io import read_masks

    paths = [os.path.join(masks_dir, f) for f in files]
    out = read_masks(paths)
    if len(out) != len(files):
        raise RuntimeError(
            f"Failed to read {len(files) - len(out)} of {len(files)} masks in {masks_dir}")
    if not out:
        raise FileNotFoundError(f"No .png masks in {masks_dir}")
    return out


def _save_extrinsic_json(out_path: str, *, T: np.ndarray, intr: Intrinsics,
                         urdf_root_link: str, fit_stats: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    blob = {
        "T_cam_in_urdf_root": T.astype(float).tolist(),
        "convention": "opencv (x-right, y-down, z-forward)",
        "intrinsics": {
            "fx": intr.fx, "fy": intr.fy,
            "cx": intr.cx, "cy": intr.cy,
            "width": intr.width, "height": intr.height,
        },
        "urdf_root_link": urdf_root_link,
        "fit_stats": fit_stats,
    }
    with open(out_path, "w") as f:
        json.dump(blob, f, indent=2)
    print(f"\n[fit_extrinsic] Wrote → {out_path}")


def main() -> int:
    p = argparse.ArgumentParser(
        description="Silhouette-based extrinsic fitter (URDF ↔ SAM3 mask).",
    )

    p.add_argument("--urdf", required=True, help="URDF file path")
    p.add_argument("--mesh_search_dirs", nargs="*", default=None,
                   help="Extra directories to search for mesh files.")
    p.add_argument("--n_points_per_link", type=int, default=2000,
                   help="Surface samples per visual link for point-CMA fitting.")

    p.add_argument("--joints", required=True,
                   help="(N, J) joints (.npy or .json).")
    p.add_argument("--joint_names", nargs="+", default=None,
                   help="Ordered list of URDF joint names mapped to the "
                        "columns of --joints (length must equal J). If "
                        "omitted, looks for --joint_names_json.")
    p.add_argument("--joint_names_json", default=None,
                   help="JSON file with a list of joint names (alt to --joint_names).")

    p.add_argument("--intrinsics", required=True,
                   help="Camera intrinsics JSON (fx, fy, cx, cy, "
                        "image_width, image_height).")
    p.add_argument("--masks_dir", required=True,
                   help="Directory of NNNNN.png GT masks aligned with --joints.")

    p.add_argument("--n_select", type=int, default=16,
                   help="Number of informative frames to use for fitting.")
    p.add_argument("--min_area_frac", type=float, default=0.01,
                   help="Drop frames whose mask area < this fraction of image area.")
    p.add_argument("--no_ignore_missing_gt", action="store_true",
                   help="Do not exclude regions where SAM3 missed a whole part (on "
                        "DROID typically the robot base). By default a large "
                        "projected region with no mask under it AND no uncovered "
                        "mask beside it is treated as missing ground truth and "
                        "dropped from the IoU union, instead of biasing the pose.")
    p.add_argument("--gripper_weight", type=float, default=0.25,
                   help="Weight of the GRIPPER term in the fit objective (0 disables). "
                        "Mean silhouette IoU is area-weighted, so the gripper barely "
                        "moves it — on a DROID ext view a 1 cm gripper error costs "
                        "~0.0001 IoU. This adds the fraction of the projected gripper "
                        "that lands on the robot mask as a second term, so the "
                        "optimiser is actually penalised for misplacing it.")
    p.add_argument("--gripper_links", default=r"(?i)(robotiq|gripper|finger|knuckle|pad|hand)",
                   help="Regex matching the URDF link names that make up the gripper.")
    p.add_argument("--max_area_pct", type=float, default=65.0,
                   help="Frame selection: drop masks above this percentile of the "
                        "non-empty areas. On DROID the biggest masks are the most "
                        "contaminated (arm merged with the mounting rail and the "
                        "operator), so excluding them measurably helps.")

    # ── CMA-ES finetune controls ──
    p.add_argument("--refine_iters", type=int, default=1200)
    p.add_argument("--refine_lr", type=float, default=5e-4)
    p.add_argument("--refine_popsize", type=int, default=12)
    p.add_argument("--refine_seed", type=int, default=17)
    # ── optional COARSE pre-stage ────────────────────────────────────────
    # The finetune's step sizes (from --refine_lr: ~1.15 deg / 0.5 cm) are sized
    # to polish a hand-picked pose. A warm start that is tens of centimetres out
    # -- e.g. DROID's own stored extrinsic, measured 12-28 cm and up to 25 deg off
    # -- is many sigma away and will not be reached. Enable a coarse stage with
    # explicit, decoupled step sizes first; the finetune then polishes its result.
    p.add_argument("--coarse_iters", type=int, default=0,
                   help="Evaluations for an optional COARSE CMA-ES stage run BEFORE "
                        "the finetune (0 = disabled, the default). Use when the warm "
                        "start may be far from the answer.")
    p.add_argument("--coarse_sigma_trans", type=float, default=0.10,
                   help="Coarse translation step size in METRES (default 0.10). Rule "
                        "of thumb: ~1/3 of the largest plausible position error.")
    p.add_argument("--coarse_sigma_rot_deg", type=float, default=10.0,
                   help="Coarse rotation step size in DEGREES (default 10). Decoupled "
                        "from --coarse_sigma_trans, unlike the lr-derived finetune.")
    p.add_argument("--coarse_popsize", type=int, default=16)
    p.add_argument("--coarse_size", type=int, default=320,
                   help="Mask resolution for the coarse stage (smaller = faster).")
    p.add_argument("--refine_size", type=int, default=480,
                   help="Long-side resolution at which to render & compare "
                        "during refinement (0 to use full-res masks).")

    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True, help="Output extrinsic JSON.")
    p.add_argument("--debug_overlay_dir", default=None,
                   help="If set, render predicted vs GT mask overlays here.")
    p.add_argument("--no_overlay_video", action="store_true",
                   help="Skip the full-episode debug overlay video written next to --output "
                        "(overlay.mp4: projected silhouette in red, GT mask uncovered in green).")
    p.add_argument("--init_T_json", required=True,
                   help="REQUIRED. JSON with a 4x4 'T_cam_in_root' (or "
                        "'T_cam_in_urdf_root' / 'T_cam_in_gripper') warm start to "
                        "refine — normally init_extrinsic.json written by the browser "
                        "picker (spaces.extrinsic.gui_web). There is no automatic "
                        "cold-start mode: silhouette-only search is not dependable "
                        "when the masks contain large non-robot regions.")

    apply_config(p, "extrinsic.fit_extrinsic")
    args = p.parse_args()

    # ── Resolve joint names ──
    if args.joint_names:
        joint_names = list(args.joint_names)
    elif args.joint_names_json:
        with open(args.joint_names_json, "r") as f:
            joint_names = list(json.load(f))
    else:
        raise SystemExit("Must provide --joint_names or --joint_names_json.")

    # ── Parse URDF & sample mesh points ──
    print(f"[fit_extrinsic] Parsing URDF: {args.urdf}")
    model = parse_urdf(args.urdf, mesh_search_dirs=args.mesh_search_dirs)
    print(summarize(model))

    joint_name_to_idx = {n: i for i, n in enumerate(joint_names)}
    missing = [j.name for j in model.joints
               if not j.is_fixed and not j.is_mimicked and j.name not in joint_name_to_idx]
    if missing:
        print(f"[fit_extrinsic] WARNING: actuated URDF joints with no value: "
              f"{missing}  (will default to 0).")
    mimicked = [
        f"{j.name}->{j.mimic_joint}"
        for j in model.joints
        if not j.is_fixed and j.is_mimicked
    ]
    if mimicked:
        print(f"[fit_extrinsic] mimic joints: {mimicked}")

    # ── Load joints, masks, intrinsics ──
    joints = _load_joints(args.joints)
    print(f"[fit_extrinsic] joints shape={joints.shape}")
    if joints.shape[1] != len(joint_names):
        raise SystemExit(
            f"joints has {joints.shape[1]} cols but {len(joint_names)} "
            f"joint names provided."
        )
    masks = _load_masks(args.masks_dir)
    print(f"[fit_extrinsic] masks count={len(masks)}, size={masks[0].shape}")
    intr = Intrinsics.from_json(args.intrinsics)
    print(f"[fit_extrinsic] intrinsics: fx={intr.fx:.1f} fy={intr.fy:.1f} "
          f"cx={intr.cx:.1f} cy={intr.cy:.1f}  ({intr.width}×{intr.height})")

    n_frames = min(len(masks), joints.shape[0])
    if n_frames < min(len(masks), joints.shape[0]):
        print(f"[fit_extrinsic] WARNING: truncating to {n_frames} matching frames.")
    masks = masks[:n_frames]
    joints = joints[:n_frames]

    # Sanity: mask resolution matches intrinsics image size?
    Hm, Wm = masks[0].shape
    if (Wm, Hm) != (intr.width, intr.height):
        print(f"[fit_extrinsic] NOTE: masks ({Wm}×{Hm}) differ from intrinsics "
              f"({intr.width}×{intr.height}); rescaling intrinsics to match masks.")
        intr = intr.scaled(Wm, Hm)

    # ── Pick informative frames ──
    selected = select_informative_frames(
        masks, joints, n_select=args.n_select, min_area_frac=args.min_area_frac,
        max_area_pct=args.max_area_pct,
    )
    print(f"[fit_extrinsic] selected {len(selected)} / {n_frames} frames: "
          f"{selected[:10]}{'...' if len(selected) > 10 else ''}")

    if not selected:
        raise SystemExit("No frames met the selection criteria.")

    # ── Run the fit ──
    refine_cfg = RefineConfig(
        n_iters=args.refine_iters,
        lr=args.refine_lr,
        popsize=args.refine_popsize,
        seed=args.refine_seed,
        refine_size=args.refine_size,
    )

    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"[fit_extrinsic] CUDA not available, falling back to {device}.")

    # ── Warm start (required) ──
    with open(args.init_T_json, "r") as f:
        blob = json.load(f)
    initial_T = None
    for key in ("T_cam_in_root", "T_cam_in_urdf_root", "T_cam_in_gripper"):
        if key in blob:
            initial_T = np.asarray(blob[key], dtype=np.float32)
            print(f"[fit_extrinsic] warm start from '{args.init_T_json}' ['{key}']")
            break
    if initial_T is None:
        raise SystemExit(
            f"init_T_json {args.init_T_json!r} has no recognised "
            f"4×4 key (T_cam_in_root / T_cam_in_urdf_root / T_cam_in_gripper)."
        )

    # ── optional COARSE stage: move the warm start into the right basin ──
    coarse_stats = None
    if int(args.coarse_iters) > 0:
        from spaces.extrinsic.fit import point_cma_refine_fit, set_objective_device

        # The coarse stage drives the objective directly, so it must point it at
        # the GPU itself -- fit_extrinsic() only does that for its own call, which
        # runs AFTER this. Without it the 4000 coarse evaluations fell back to the
        # numpy path: ~140 s instead of ~3 s, i.e. almost the entire fit's cost.
        set_objective_device(device)
        from spaces.extrinsic.kinematics import (
            build_fk_plan, forward_kinematics, transform_points_to_root,
        )
        from spaces.extrinsic.urdf_loader import sample_link_points as _sample

        _sample(model, n_points_per_link=args.n_points_per_link, verbose=False)
        _plan = build_fk_plan(model, joint_name_to_idx, device="cpu")
        with torch.no_grad():
            _pts = transform_points_to_root(
                _plan, forward_kinematics(
                    _plan, torch.tensor(joints[selected], dtype=torch.float32))
            ).cpu().numpy()
        sigma_rot = float(np.radians(args.coarse_sigma_rot_deg))
        print(f"[fit_extrinsic] COARSE stage: sigma_trans="
              f"{args.coarse_sigma_trans*100:.1f} cm  sigma_rot="
              f"{args.coarse_sigma_rot_deg:.1f}°  evals={args.coarse_iters}  "
              f"size={args.coarse_size}")
        T_coarse, c_info = point_cma_refine_fit(
            initial_T, _pts, [masks[i] for i in selected], intr,
            RefineConfig(n_iters=int(args.coarse_iters),
                         popsize=int(args.coarse_popsize),
                         seed=int(args.refine_seed),
                         refine_size=int(args.coarse_size),
                         sigma_rot=sigma_rot,
                         sigma_trans=float(args.coarse_sigma_trans)),
            verbose=False)
        coarse_stats = {
            "iou_init": float(1.0 - c_info["initial_cost"]),
            "iou_final": float(1.0 - c_info["final_cost"]),
            "sigma_trans_m": float(args.coarse_sigma_trans),
            "sigma_rot_deg": float(args.coarse_sigma_rot_deg),
            "n_evals": int(args.coarse_iters),
        }
        print(f"[fit_extrinsic] COARSE: IoU {coarse_stats['iou_init']:.4f} -> "
              f"{coarse_stats['iou_final']:.4f}"
              + ("  (kept warm start)" if c_info.get("kept_initial") else ""))
        initial_T = np.asarray(T_coarse, dtype=np.float32)

    result = fit_extrinsic(
        model=model,
        joint_name_to_idx=joint_name_to_idx,
        joints_all=joints,
        masks_all=masks,
        intr=intr,
        selected_indices=selected,
        initial_T=initial_T,
        refine_cfg=refine_cfg,
        n_points_per_link=args.n_points_per_link,
        device=device,
        gripper_weight=float(args.gripper_weight),
        gripper_link_re=args.gripper_links,
        ignore_missing_gt=not args.no_ignore_missing_gt,
    )

    print(f"\n[fit_extrinsic] mean IoU: warm start {result['iou_init']:.4f} -> "
          f"finetuned {result['iou_final']:.4f}"
          f"{'  (kept the warm start)' if result['kept_initial'] else ''}")
    print(f"[fit_extrinsic] T_cam_in_urdf_root =\n{result['T_cam_in_root']}")

    _save_extrinsic_json(
        args.output,
        T=result["T_cam_in_root"],
        intr=intr,
        urdf_root_link=model.root_link,
        fit_stats={
            "mode": ("warmstart+cma_coarse+cma_finetune" if coarse_stats
                     else "warmstart_gui+cma_finetune"),
            "coarse": coarse_stats,
            "iou_init": float(result["iou_init"]),
            "iou_final": float(result["iou_final"]),
            "iou_stage": float(result["iou_stage"]),
            "kept_initial": bool(result["kept_initial"]),
            "final_cost_full": float(result["final_cost_full"]),
            "n_frames_used": len(selected),
            "selected_frames": list(map(int, selected)),
            "init_T_json": str(args.init_T_json),
            "refine_wall_time_s": float(result["refine_info"]["wall_time_s"]),
            "refine_backend": result["refine_backend"],
            "refine_render_mode": result["refine_info"].get("render_mode"),
        },
    )

    # ── Full-episode overlay video (debug), written next to --output ──
    if not args.no_overlay_video:
        from .overlay import render_overlay_video
        vid_path = os.path.join(os.path.dirname(os.path.abspath(args.output)), "overlay.mp4")
        try:
            p = render_overlay_video(
                vid_path, model=model, joint_name_to_idx=joint_name_to_idx,
                joints_all=joints, T_cam_in_root=result["T_cam_in_root"],
                intr=intr, frames=None, masks=masks, device=device,
            )
            if p:
                print(f"[fit_extrinsic] wrote overlay video ({len(joints)} frames) -> {p}")
        except Exception as e:
            print(f"[fit_extrinsic] overlay video failed: {e}")

    # ── Optional debug overlays ──
    if args.debug_overlay_dir:
        os.makedirs(args.debug_overlay_dir, exist_ok=True)
        from .camera import project_points_numpy
        from .kinematics import build_fk_plan, forward_kinematics, transform_points_to_root
        from .renderer import splat_points_hard

        plan = build_fk_plan(model, joint_name_to_idx, device=device)
        q_sel = torch.tensor(joints[selected], dtype=torch.float32, device=device)
        with torch.no_grad():
            tfs = forward_kinematics(plan, q_sel)
            pts_root = transform_points_to_root(plan, tfs).cpu().numpy()

        for b, idx in enumerate(selected):
            uv, in_front = project_points_numpy(pts_root[b], result["T_cam_in_root"], intr)
            pred = splat_points_hard(uv, in_front, intr.height, intr.width, dilate_radius=2)
            gt = masks[idx]
            H, W = gt.shape
            overlay = np.zeros((H, W, 3), dtype=np.uint8)
            overlay[..., 1] = gt * 255            # GT  → green
            overlay[..., 2] = pred * 255          # pred → red
            out_path = os.path.join(
                args.debug_overlay_dir, f"{idx:05d}_overlay.png",
            )
            cv2.imwrite(out_path, overlay)
        print(f"[fit_extrinsic] wrote {len(selected)} overlays → {args.debug_overlay_dir}/")

    return 0


if __name__ == "__main__":
    sys.exit(main())
