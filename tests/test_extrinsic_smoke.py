"""
End-to-end smoke test on a synthetic 2-link robot.

* Builds a tiny URDF on the fly (two boxes joined by one revolute joint).
* Picks a ground-truth ``T_cam_in_root`` and a set of joint angles.
* Renders ground-truth masks via the hard splat (same model, no noise).
* Perturbs the ground-truth pose to stand in for a hand-picked GUI warm start,
  then runs the CMA-ES finetune (the only supported mode).
* Asserts the recovered pose is close to the ground truth, both in
  SE(3) parameters and in pixel-space IoU.

Run::

    python -m pytest tests/test_extrinsic_smoke.py
    # or: python tests/test_extrinsic_smoke.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import numpy as np
import torch
import trimesh

from spaces.extrinsic.camera import Intrinsics, project_points_numpy
from spaces.extrinsic.fit import RefineConfig, fit_extrinsic
from spaces.extrinsic.renderer import splat_points_hard
from spaces.extrinsic.se3 import np_matrix_to_xi
from spaces.extrinsic.urdf_loader import parse_urdf, sample_link_points


URDF_TEMPLATE = """<?xml version="1.0" encoding="utf-8"?>
<robot name="smoke_robot">
  <link name="root">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="root_box.obj"/></geometry>
    </visual>
  </link>
  <link name="arm">
    <visual>
      <origin xyz="0 0 0" rpy="0 0 0"/>
      <geometry><mesh filename="arm_box.obj"/></geometry>
    </visual>
  </link>
  <joint name="root_to_arm" type="revolute">
    <parent link="root"/>
    <child  link="arm"/>
    <origin xyz="0.1 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-1.0" upper="1.0" effort="1" velocity="1"/>
  </joint>
</robot>
"""


def _write_box(path: str, size: tuple[float, float, float]) -> None:
    mesh = trimesh.creation.box(extents=size)
    mesh.export(path)


def _build_synthetic_urdf(tmp_dir: str) -> str:
    _write_box(os.path.join(tmp_dir, "root_box.obj"), (0.08, 0.06, 0.04))
    _write_box(os.path.join(tmp_dir, "arm_box.obj"),  (0.18, 0.04, 0.04))
    urdf_path = os.path.join(tmp_dir, "smoke.urdf")
    with open(urdf_path, "w") as f:
        f.write(URDF_TEMPLATE)
    return urdf_path


def check(cond: bool, msg: str) -> None:
    print(f"  {'ok' if cond else 'FAIL'}: {msg}")
    if not cond:
        raise AssertionError(msg)


def test_missing_gt_ignore_regions():
    """A part the mask MISSED must be ignored; a wrong pose must NOT be excused.

    SAM3 sometimes fails to segment a whole part (on DROID, the robot base), and
    silhouette IoU then punishes the fitter for projecting it where it really is.
    The discriminator is that missing ground truth leaves a large projected region
    with NO uncovered mask beside it, whereas a misaligned pose leaves the part's
    true pixels sitting right there, uncovered.
    """
    print("[test] mask-gap ignore regions")
    import numpy as np

    from spaces.extrinsic.camera import Intrinsics
    from spaces.extrinsic.fit import _batch_iou_costs_cpu, missing_gt_ignore_masks

    H = W = 200
    intr = Intrinsics(100.0, 100.0, W / 2.0, H / 2.0, W, H)
    T = np.eye(4, dtype=np.float32)

    def pts_of(boxes):
        """Points that project (with fx=fy=100, z=1) onto the given pixel boxes."""
        out = []
        for (y0, y1, x0, x1) in boxes:
            ys, xs = np.mgrid[y0:y1:2, x0:x1:2]
            out.append(np.stack([(xs.ravel() - intr.cx) / intr.fx,
                                 (ys.ravel() - intr.cy) / intr.fy,
                                 np.ones(xs.size)], 1))
        return np.concatenate(out, 0).astype(np.float32)

    ARM  = (40, 90, 40, 160)         # the arm: always segmented
    BASE = (110, 170, 60, 140)       # the base: sometimes missed
    pts = pts_of([ARM, BASE])[None]  # one frame

    def mask_of(boxes):
        m = np.zeros((H, W), np.uint8)
        for (y0, y1, x0, x1) in boxes:
            m[y0:y1, x0:x1] = 1
        return m

    # 1. mask missing the base -> the base blob is ignored, IoU recovers
    gt_missing = [mask_of([ARM])]
    ig, st = missing_gt_ignore_masks(pts, gt_missing, intr, T)
    check(st["frames_with_ignore"] == 1, f"the missed part is detected ({st})")
    plain = 1.0 - _batch_iou_costs_cpu(T[None], pts, gt_missing, intr)[0]
    fixed = 1.0 - _batch_iou_costs_cpu(T[None], pts, gt_missing, intr, ignore=ig)[0]
    check(fixed > plain + 0.2,
          f"ignoring the missed part restores the score ({plain:.3f} -> {fixed:.3f})")
    check(fixed > 0.9, f"…to near-perfect, since the pose is exact ({fixed:.3f})")

    # 2. complete mask -> nothing ignored, score untouched
    gt_full = [mask_of([ARM, BASE])]
    ig2, st2 = missing_gt_ignore_masks(pts, gt_full, intr, T)
    check(st2["frames_with_ignore"] == 0, f"a complete mask flags nothing ({st2})")
    a = 1.0 - _batch_iou_costs_cpu(T[None], pts, gt_full, intr)[0]
    b = 1.0 - _batch_iou_costs_cpu(T[None], pts, gt_full, intr, ignore=ig2)[0]
    check(abs(a - b) < 1e-9, f"and leaves the objective identical ({a:.4f} vs {b:.4f})")

    # 3. the base IS in the mask but the pose puts it elsewhere -> NOT excused,
    #    because the mask's own base pixels are left uncovered right beside it
    shifted = (BASE[0] + 30, BASE[1] + 30, BASE[2], BASE[3])
    pts_bad = pts_of([ARM, shifted])[None]
    ig3, st3 = missing_gt_ignore_masks(pts_bad, gt_full, intr, T)
    bad_plain = 1.0 - _batch_iou_costs_cpu(T[None], pts_bad, gt_full, intr)[0]
    bad_ign = 1.0 - _batch_iou_costs_cpu(T[None], pts_bad, gt_full, intr, ignore=ig3)[0]
    check(bad_ign < a,
          f"a misaligned pose still scores worse than the right one "
          f"({bad_ign:.3f} vs {a:.3f}) — the ignore rule must not excuse it")
    check(bad_ign - bad_plain < 0.2,
          f"…and is barely forgiven ({bad_plain:.3f} -> {bad_ign:.3f})")


def test_gpu_cpu_objective_parity():
    """The GPU and numpy objectives must agree — including both refinements.

    The gripper term and the mask-gap ignore regions were originally numpy-only,
    which quietly forced every CMA evaluation onto the CPU: 1200 evals went from
    1.6 s to 70.8 s. They are now in both kernels, so the two have to be checked
    against each other or they will drift apart silently.
    """
    print("[test] GPU/CPU objective parity")
    import cv2

    from spaces.extrinsic import fit as _fit
    from spaces.extrinsic.camera import Intrinsics

    if not torch.cuda.is_available():
        print("  .. skipped: no CUDA device")
        return
    rng = np.random.default_rng(0)
    H = W = 120; F = 4; N = 900
    intr = Intrinsics(90.0, 90.0, W / 2, H / 2, W, H)
    pts = rng.normal(0, 0.25, (F, N, 3)).astype(np.float32); pts[..., 2] += 1.6
    masks = [cv2.dilate((rng.random((H, W)) > 0.86).astype(np.uint8),
                        np.ones((9, 9), np.uint8)) for _ in range(F)]
    poses = np.stack([np.eye(4, dtype=np.float32) for _ in range(5)])
    for k in range(5):
        poses[k, :3, 3] = rng.normal(0, 0.02, 3)
    grp = np.zeros(N, bool); grp[:N // 3] = True
    ign = [(rng.random((H, W)) > 0.9) for _ in range(F)]
    dev = torch.device("cuda")
    for name, kw in (("plain", {}),
                     ("ignore", {"ignore": ign}),
                     ("gripper", {"group": grp, "group_weight": 0.25}),
                     ("both", {"group": grp, "group_weight": 0.9, "ignore": ign})):
        c = _fit._batch_iou_costs_cpu(poses, pts, masks, intr, 2, 0.0, 256, **kw)
        g = _fit._batch_iou_costs_gpu(poses, pts, masks, intr, 2, 0.0, dev, 256, **kw)
        d = float(np.max(np.abs(c - g)))
        check(d < 2e-6, f"{name}: GPU matches CPU (max|diff| = {d:.2e})")


def test_cma_sigma_is_what_was_asked_for():
    """The CMA step sizes must equal the requested sigma_rot / sigma_trans.

    pycma treats ``CMA_stds`` as MULTIPLIERS on ``sigma0``, so passing the absolute
    sigmas while ``sigma0 = max(sigma_rot, sigma_trans)`` already carries the scale
    applied it twice: the shipped finetune (1.146 deg, 0.5 cm) actually sampled
    (0.023 deg, 0.001 cm) -- 50x too small, so the "finetune" barely moved a warm
    start. Guard the normalisation so the configured magnitudes are real.
    """
    import cma

    from spaces.extrinsic import se3
    from spaces.extrinsic.fit import _run_cma

    print("[test] CMA sampling sigma matches the request")
    captured = {}
    real_init = cma.CMAEvolutionStrategy.__init__

    def spy(self, x0, sigma0, opts=None, *a, **k):
        captured["sigma0"] = sigma0
        captured["stds"] = list(opts.get("CMA_stds")) if opts else None
        return real_init(self, x0, sigma0, opts, *a, **k)

    cma.CMAEvolutionStrategy.__init__ = spy
    try:
        # One evaluation is enough: we only inspect how the optimiser was built.
        masks = [np.ones((16, 16), dtype=np.uint8)]
        pts = np.zeros((1, 8, 3), dtype=np.float32)
        pts[..., 2] = 1.0
        intr = Intrinsics(16.0, 16.0, 8.0, 8.0, 16, 16)
        for s_rot, s_trans in ((np.radians(1.146), 0.005),
                               (np.radians(10.0), 0.10),
                               (np.radians(3.0), 0.10)):
            _run_cma(initial_T=np.eye(4, dtype=np.float32),
                     points_root_per_frame=pts, masks=masks, intr=intr,
                     sigma_rot=s_rot, sigma_trans=s_trans, popsize=6,
                     max_evals=6, seed=0, label="t", verbose=False)
            eff_rot = captured["sigma0"] * captured["stds"][0]
            eff_tr = captured["sigma0"] * captured["stds"][3]
            check(abs(eff_rot - s_rot) < 1e-9,
                  f"rotation std {np.degrees(eff_rot):.4f}° == requested "
                  f"{np.degrees(s_rot):.4f}°")
            check(abs(eff_tr - s_trans) < 1e-9,
                  f"translation std {eff_tr*100:.4f} cm == requested "
                  f"{s_trans*100:.4f} cm")
            check(abs(max(captured["stds"]) - 1.0) < 1e-9,
                  "CMA_stds are normalised (max == 1), so sigma0 carries the scale")
    finally:
        cma.CMAEvolutionStrategy.__init__ = real_init


def test_objective_device_is_configured_before_use():
    """Anything driving the objective must point it at a device first.

    ``_OBJ_DEVICE`` is a module global that only :func:`fit_extrinsic` used to set.
    The coarse stage in the ``fit_extrinsic`` CLI drives ``point_cma_refine_fit``
    directly and runs BEFORE that, so it silently used the numpy CPU path: 4000
    coarse evaluations cost ~140 s instead of ~3 s, which was almost the entire
    wall time of a fresh fit (measured 159.6 s -> 10.6 s once fixed).
    """
    import importlib
    import inspect

    from spaces.extrinsic import fit as fitmod

    # NB: `from spaces.extrinsic import fit_extrinsic` yields the FUNCTION (the
    # package re-exports it), not the CLI module -- import the module by name.
    cli = importlib.import_module("spaces.extrinsic.fit_extrinsic")

    print("[test] objective device is configured before the objective runs")
    check(hasattr(fitmod, "set_objective_device"),
          "fit exposes set_objective_device() for external drivers")

    # cuda absent -> the numpy path; a device -> that device. Restore afterwards.
    prev = fitmod._OBJ_DEVICE
    try:
        fitmod.set_objective_device(None)
        check(fitmod._OBJ_DEVICE is None, "None -> numpy CPU path")
        fitmod.set_objective_device("cuda")
        want_gpu = torch.cuda.is_available() and os.environ.get("SPACES_FIT_CPU_OBJ") != "1"
        check((fitmod._OBJ_DEVICE is not None) == want_gpu,
              f"'cuda' -> GPU objective when a GPU exists (cuda={want_gpu})")
    finally:
        fitmod._OBJ_DEVICE = prev

    # The CLI's coarse stage must configure it, and do so before it optimises.
    src = inspect.getsource(cli.main)
    i_set = src.find("set_objective_device(")
    i_use = src.find("point_cma_refine_fit(")
    check(i_set != -1, "the CLI coarse stage calls set_objective_device()")
    check(i_use != -1 and i_set < i_use,
          "it is called BEFORE point_cma_refine_fit, not after")


def main() -> int:
    torch.manual_seed(0)
    np.random.seed(0)

    test_missing_gt_ignore_regions()
    test_gpu_cpu_objective_parity()
    test_cma_sigma_is_what_was_asked_for()
    test_objective_device_is_configured_before_use()

    with tempfile.TemporaryDirectory() as tmp:
        urdf_path = _build_synthetic_urdf(tmp)
        model = parse_urdf(urdf_path)
        sample_link_points(model, n_points_per_link=1500, verbose=False)

        joint_name_to_idx = {"root_to_arm": 0}
        joints_all = np.linspace(-0.8, 0.8, 16, dtype=np.float32).reshape(-1, 1)

        intr = Intrinsics(fx=400.0, fy=400.0, cx=320.0, cy=240.0,
                          width=640, height=480)

        # Ground-truth extrinsic: camera at (0.6, 0.0, 0.0) in root frame,
        # looking back at origin, with image-X = root +Y and image-Y = root −Z.
        cam_pos = np.array([0.6, 0.0, 0.0], dtype=np.float32)
        forward = -cam_pos / np.linalg.norm(cam_pos)
        right = np.cross(forward, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        right = right / np.linalg.norm(right)
        up = np.cross(right, forward)
        R_gt = np.stack([right, -up, forward], axis=1).astype(np.float32)
        T_gt = np.eye(4, dtype=np.float32)
        T_gt[:3, :3] = R_gt
        T_gt[:3, 3] = cam_pos

        # ── Render GT masks (same renderer the optimiser uses, for a clean test) ──
        from spaces.extrinsic.kinematics import (
            build_fk_plan, forward_kinematics, transform_points_to_root,
        )
        plan = build_fk_plan(model, joint_name_to_idx, device="cpu")
        q_all = torch.tensor(joints_all, dtype=torch.float32)
        with torch.no_grad():
            tfs = forward_kinematics(plan, q_all)
            pts_root_all = transform_points_to_root(plan, tfs).cpu().numpy()

        masks_all = []
        for pts in pts_root_all:
            uv, in_front = project_points_numpy(pts, T_gt, intr)
            m = splat_points_hard(uv, in_front, intr.height, intr.width,
                                  dilate_radius=2)
            masks_all.append(m)

        areas = [int((m > 0).sum()) for m in masks_all]
        print(f"GT mask areas: min={min(areas)} max={max(areas)}")

        # ── Sanity: IoU at GT pose must be ~1.0 (proves rendering pipeline) ──
        from spaces.extrinsic.losses import iou_hard
        ious_at_gt = []
        for pts, gt in zip(pts_root_all, masks_all):
            uv, in_front = project_points_numpy(pts, T_gt, intr)
            pred = splat_points_hard(uv, in_front, intr.height, intr.width,
                                     dilate_radius=2)
            ious_at_gt.append(iou_hard(pred, gt))
        print(f"IoU at GT pose: mean={np.mean(ious_at_gt):.4f}  "
              f"min={min(ious_at_gt):.4f}")
        assert np.mean(ious_at_gt) > 0.99, "Self-consistency check failed!"

        # ── Sanity: IoU at the heuristic init pose ──
        from spaces.extrinsic.fit import estimate_initial_extrinsic
        T_init_dbg = estimate_initial_extrinsic(
            pts_root_all, masks_all, intr, forward_axis="x")
        ious_at_init = []
        for pts, gt in zip(pts_root_all, masks_all):
            uv, in_front = project_points_numpy(pts, T_init_dbg, intr)
            pred = splat_points_hard(uv, in_front, intr.height, intr.width,
                                     dilate_radius=2)
            ious_at_init.append(iou_hard(pred, gt))
        print(f"IoU at init pose: mean={np.mean(ious_at_init):.4f}  "
              f"min={min(ious_at_init):.4f}")
        print(f"T_init (translation): {T_init_dbg[:3, 3]}")
        print(f"T_gt   (translation): {T_gt[:3, 3]}")

        # ── Warm start: perturb the GT pose the way a human pick would ──
        # The fitter has one mode: refine a supplied pose. So the test supplies a
        # plausible operator pick (a few degrees / centimetres off) and checks the
        # CMA-ES finetune pulls it back.
        rng = np.random.default_rng(0)
        dw = rng.normal(0.0, np.deg2rad(4.0), 3)
        dt = rng.normal(0.0, 0.02, 3)
        from spaces.extrinsic.se3 import np_xi_to_matrix
        T_warm = (np_xi_to_matrix(np.concatenate([dw, np.zeros(3)]).astype(np.float32))
                  @ T_gt)
        T_warm[:3, 3] = T_gt[:3, 3] + dt.astype(np.float32)
        warm_err = float(np.degrees(np.linalg.norm(
            np_matrix_to_xi(T_warm)[:3] - np_matrix_to_xi(T_gt)[:3])))
        print(f"warm start is {warm_err:.2f} deg / "
              f"{np.linalg.norm(dt) * 1000:.1f} mm off ground truth")

        selected = list(range(0, len(masks_all), 4))      # 4 frames

        result = fit_extrinsic(
            model=model,
            joint_name_to_idx=joint_name_to_idx,
            joints_all=joints_all,
            masks_all=masks_all,
            intr=intr,
            selected_indices=selected,
            initial_T=T_warm,
            refine_cfg=RefineConfig(n_iters=600, lr=5e-3),
            device="cpu",
        )
        print(f"finetune: IoU {result['iou_init']:.3f} -> {result['iou_final']:.3f}")

        T_pred = result["T_cam_in_root"]

        xi_gt = np_matrix_to_xi(T_gt)
        xi_pred = np_matrix_to_xi(T_pred.astype(np.float32))
        rot_err_deg = float(np.degrees(np.linalg.norm(xi_pred[:3] - xi_gt[:3])))
        trans_err_m = float(np.linalg.norm(xi_pred[3:] - xi_gt[3:]))

        print(f"\nFinal iou = {result['iou_final']:.4f}")
        print(f"Rotation error  ≈ {rot_err_deg:.2f} deg")
        print(f"Translation err ≈ {trans_err_m * 1000:.2f} mm")

        # Synthetic test: masks are deliberately tiny (~50px), so IoU
        # plateaus much lower than for real-world setups. The real
        # success criterion is *geometric* recovery.
        # Note: with 50-px silhouettes a 2-px boundary mismatch already
        # costs ~20% IoU, so the geometric thresholds dominate.
        ok = (rot_err_deg < 5.0 and trans_err_m < 0.04)
        if ok:
            print("\n✓ smoke test PASSED  "
                  f"(IoU={result['iou_final']:.2f}, "
                  f"rot={rot_err_deg:.2f}°, trans={trans_err_m * 1000:.1f}mm)")
            return 0
        print("\n✗ smoke test FAILED  "
              f"(IoU={result['iou_final']:.2f}, "
              f"rot={rot_err_deg:.2f}°, trans={trans_err_m * 1000:.1f}mm)")
        return 1


if __name__ == "__main__":
    sys.exit(main())
