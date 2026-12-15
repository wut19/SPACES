"""Point-cloud CMA-ES extrinsic fitter.

The fitter optimizes one camera pose ``T_cam_in_root`` shared by all selected
frames. Per-frame robot motion enters only through FK and the URDF point cloud.
Both stages use the same objective: hard IoU between projected point splats and
the target masks.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, replace

from typing import Optional

import numpy as np
import torch

try:
    import cma
except ImportError as exc:
    raise ImportError("Please `pip install cma` (used for CMA-ES fitting).") from exc

from . import losses, renderer, se3
from .camera import Intrinsics, project_points_numpy
from .kinematics import build_fk_plan, forward_kinematics, transform_points_to_root
from .urdf_loader import URDFModel, sample_link_points


@dataclass
class RefineConfig:
    n_iters: int = 1200
    lr: float = 5e-4
    popsize: int = 12
    seed: int = 17
    refine_size: int = 480
    # CMA step sizes. By default they are derived from ``lr``
    # (sigma_rot = lr*20, sigma_trans = lr*5 -- a fixed 4:1 rad-per-metre ratio),
    # which cannot express e.g. "10 cm of translation but only 3 deg of rotation".
    # Set either of these to override that coupling; units are radians and metres.
    # Useful for a COARSE stage whose translation error is much larger, in sigma
    # terms, than its rotation error -- as with DROID's stored extrinsics.
    sigma_rot: Optional[float] = None
    sigma_trans: Optional[float] = None
    # Mean silhouette IoU is AREA-weighted, so the gripper — a few percent of the
    # projected robot — barely moves it: on a DROID ext view a 1 cm gripper error
    # costs ~0.0001 IoU, i.e. the optimiser cannot see it. This adds a second term
    # scored on the gripper points alone (the fraction of the projected gripper
    # that lands on the robot mask), so a misplaced gripper is actually penalised:
    #   score = (1 - w) * meanIoU(all points) + w * meanCoverage(gripper points)
    # ``group_mask`` is a boolean over the point array marking the gripper points.
    group_weight: float = 0.0
    group_mask: Optional[np.ndarray] = None
    # Ignore pixels where the MASK is missing a part (see
    # :func:`missing_gt_ignore_masks`): computed once at the warm start, frozen.
    ignore_missing_gt: bool = True
    ignore_min_frac: float = 0.05
    ignore_fn_ratio: float = 3.0


def missing_gt_ignore_masks(
    points_root_per_frame: np.ndarray,
    masks: list[np.ndarray],
    intr: Intrinsics,
    T: np.ndarray,
    *,
    min_frac: float = 0.05,
    fn_ratio: float = 3.0,
    neighborhood: int = 15,
    dilate_radius: int = 2,
) -> tuple[list[np.ndarray], dict]:
    """Per-frame "don't care" regions where the MASK — not the pose — is wrong.

    SAM3 sometimes misses a whole part (on DROID typically the robot base: the
    ``"robotic arm"`` prompt does not always claim the pedestal). Silhouette IoU
    then punishes the fitter for projecting that part where it really is, which
    biases the pose. Measured on this dataset, a frame whose base is missing puts
    85-91% of all false-positive pixels in ONE blob with no matching false
    negative, while a well-segmented frame's false positives are fragmented edge
    noise (largest blob 18-27% of the total, with a comparable false negative).

    So a false-positive component is treated as missing ground truth when it is
    big (``>= min_frac`` of the mask) AND unexplained — no false-negative area of
    comparable size (within ``1/fn_ratio``) lies within ``neighborhood`` px of it.
    That second test is what keeps a genuinely WRONG pose from excusing itself: if
    the mask does contain the part, its pixels sit right there, uncovered.

    Computed ONCE at the warm-start pose ``T`` (the human pick) and then frozen,
    so the objective stays a fixed function of the pose — recomputing it per
    evaluation would let a pose manufacture its own excuse.

    Returns ``(ignore_masks, stats)``.
    """
    import cv2

    H, W = masks[0].shape
    Tm = np.asarray(T, dtype=np.float32)
    out, n_frames_hit, n_px = [], 0, 0
    k = np.ones((2 * int(neighborhood) + 1,) * 2, np.uint8)
    for pts, gt in zip(points_root_per_frame, masks):
        g = np.asarray(gt) > 0
        uv, in_front = project_points_numpy(pts, Tm, intr)
        pred = renderer.splat_points_hard(uv, in_front, H, W,
                                          dilate_radius=dilate_radius).astype(bool)
        fp = pred & ~g
        fn = g & ~pred
        ig = np.zeros((H, W), bool)
        area_gt = max(int(g.sum()), 1)
        n, lab, st, _ = cv2.connectedComponentsWithStats(fp.astype(np.uint8), 8)
        for i in range(1, n):
            a = int(st[i, 4])
            if a < min_frac * area_gt:
                continue
            comp = lab == i
            near = cv2.dilate(comp.astype(np.uint8), k).astype(bool)
            if float((fn & near).sum()) * float(fn_ratio) >= a:
                continue          # a comparable uncovered region: this is misalignment
            ig |= comp
        if ig.any():
            n_frames_hit += 1
            n_px += int(ig.sum())
        out.append(ig)
    return out, {"frames": len(masks), "frames_with_ignore": n_frames_hit,
                 "ignored_px": n_px}


def _resize_masks(masks: list[np.ndarray], target: int) -> tuple[list[np.ndarray], float]:
    import cv2

    h, w = masks[0].shape
    long = max(h, w)
    if target <= 0 or long <= target:
        return masks, 1.0
    scale = target / float(long)
    new_size = (int(round(w * scale)), int(round(h * scale)))
    out = [
        cv2.resize(m.astype(np.uint8), new_size, interpolation=cv2.INTER_NEAREST)
        for m in masks
    ]
    return out, scale


def estimate_initial_extrinsic(
    points_root_per_frame: np.ndarray,
    masks: list[np.ndarray],
    intr: Intrinsics,
    *,
    forward_axis: str = "x",
) -> np.ndarray:
    """Heuristic camera pose that puts the URDF point cloud near the masks."""
    all_pts = points_root_per_frame.reshape(-1, 3)
    half_extent = float(np.linalg.norm(all_pts.max(axis=0) - all_pts.min(axis=0))) * 0.5
    half_extent = max(half_extent, 0.05)

    cxs, cys, halves = [], [], []
    for mask in masks:
        ys, xs = np.where(mask > 0)
        if ys.size == 0:
            continue
        cxs.append(float(xs.mean()))
        cys.append(float(ys.mean()))
        halves.append(0.5 * max(xs.max() - xs.min() + 1, ys.max() - ys.min() + 1))
    if cxs:
        cx_px = float(np.median(cxs))
        cy_px = float(np.median(cys))
        mask_half = float(np.percentile(halves, 75))
    else:
        cx_px, cy_px = intr.cx, intr.cy
        mask_half = 0.25 * max(intr.width, intr.height)

    fx = 0.5 * (intr.fx + intr.fy)
    distance = max(fx * half_extent / max(mask_half, 1.0), 0.15)
    axis_idx = {"x": 0, "y": 1, "z": 2}[forward_axis]

    cam_pos = np.zeros(3, dtype=np.float32)
    cam_pos[axis_idx] = distance
    forward = -cam_pos / np.linalg.norm(cam_pos)
    world_up = (
        np.array([0.0, 0.0, 1.0], dtype=np.float32)
        if abs(forward[2]) < 0.95
        else np.array([0.0, 1.0, 0.0], dtype=np.float32)
    )
    right = np.cross(forward, world_up)
    right = right / max(np.linalg.norm(right), 1e-6)
    up = np.cross(right, forward)
    R_cam_in_root = np.stack([right, -up, forward], axis=1).astype(np.float32)

    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R_cam_in_root
    T[:3, 3] = cam_pos

    dx_img = (cx_px - intr.cx) * distance / intr.fx
    dy_img = (cy_px - intr.cy) * distance / intr.fy
    T[:3, 3] -= R_cam_in_root[:, 0] * dx_img + R_cam_in_root[:, 1] * dy_img
    return T


def look_at_extrinsic(
    cam_pos: np.ndarray,
    target: np.ndarray,
    world_up: tuple[float, float, float] = (0.0, 0.0, 1.0),
) -> np.ndarray:
    """Build ``T_cam_in_root`` (OpenCV: +x right, +y down, +z forward).

    The camera sits at ``cam_pos`` and looks at ``target``, both expressed in
    the URDF root frame.
    """
    cam_pos = np.asarray(cam_pos, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    fwd = target - cam_pos
    n = np.linalg.norm(fwd)
    fwd = fwd / n if n > 1e-9 else np.array([0.0, 0.0, 1.0])
    up = np.asarray(world_up, dtype=np.float64)
    if abs(float(np.dot(fwd, up))) > 0.95:           # avoid degenerate cross
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(fwd, up)
    right = right / max(np.linalg.norm(right), 1e-9)
    down = np.cross(fwd, right)                       # +y is down in OpenCV
    R = np.stack([right, down, fwd], axis=1)
    T = np.eye(4, dtype=np.float32)
    T[:3, :3] = R.astype(np.float32)
    T[:3, 3] = cam_pos.astype(np.float32)
    return T


def _point_iou_cost(
    xi: np.ndarray,
    points_root_per_frame: np.ndarray,
    masks: list[np.ndarray],
    intr: Intrinsics,
    *,
    dilate_radius: int = 2,
    trim: float = 0.0,
) -> float:
    T = se3.np_xi_to_matrix(np.asarray(xi, dtype=np.float32))
    h, w = masks[0].shape
    ious = []
    for pts, gt in zip(points_root_per_frame, masks):
        uv, in_front = project_points_numpy(pts, T, intr)
        pred = renderer.splat_points_hard(uv, in_front, h, w, dilate_radius=dilate_radius)
        ious.append(losses.iou_hard(pred, gt))
    arr = np.asarray(ious, dtype=np.float64)
    if trim > 0.0 and arr.size > 2:
        k = int(round(float(trim) * arr.size))
        if 0 < k < arr.size:
            arr = np.sort(arr)[k:]      # drop the k worst frames (robust to bad masks)
    return float(1.0 - arr.mean())


def _run_cma(
    *,
    initial_T: np.ndarray,
    points_root_per_frame: np.ndarray,
    masks: list[np.ndarray],
    intr: Intrinsics,
    sigma_rot: float,
    sigma_trans: float,
    popsize: int,
    max_evals: int,
    seed: int,
    label: str,
    verbose: bool,
    dilate_radius: int = 2,
    trim: float = 0.0,
    group: Optional[np.ndarray] = None,
    group_weight: float = 0.0,
    ignore: Optional[list] = None,
) -> tuple[np.ndarray, dict]:
    xi0 = se3.np_matrix_to_xi(initial_T.astype(np.float32))
    sigma0 = max(sigma_rot, sigma_trans)
    opts = {
        "popsize": popsize,
        "maxfevals": max(int(max_evals), 1),
        "verbose": -9,
        # Isolated RNG per instance. Threads share numpy's GLOBAL RNG, so cma's
        # default (np.random.seed(seed) + np.random.randn) races across concurrent
        # workers and makes the whole fit non-deterministic (verified: the same
        # n_select=24 fit varied 0.59..0.75 run-to-run). Give cma its own RandomState
        # via `randn` and tell it NOT to touch the global seed (seed=nan) -> every run
        # is deterministic and thread-safe.
        "seed": np.nan,
        "randn": np.random.RandomState(int(seed) & 0x7FFFFFFF).randn,
        # pycma treats CMA_stds as MULTIPLIERS on sigma0, so the per-coordinate
        # sampling std is sigma0 * CMA_stds[i] -- NOT CMA_stds[i]. Passing the
        # absolute sigmas here while sigma0 already carries the scale applied it
        # twice: sigma_rot/sigma_trans of (1.146 deg, 0.5 cm) actually sampled
        # (0.023 deg, 0.001 cm), i.e. 50x too small. Normalise by sigma0 so the
        # requested magnitudes are what CMA-ES actually draws (largest coordinate
        # gets std exactly sigma0, the other is scaled by the ratio).
        "CMA_stds": [
            sigma_rot / sigma0, sigma_rot / sigma0, sigma_rot / sigma0,
            sigma_trans / sigma0, sigma_trans / sigma0, sigma_trans / sigma0,
        ],
    }

    t0 = time.time()
    def _cost_of(xis):
        Ts = np.stack([se3.np_xi_to_matrix(np.asarray(x, np.float32)) for x in xis])
        return _batch_iou_costs(Ts, points_root_per_frame, masks, intr,
                                group=group, group_weight=group_weight, ignore=ignore,
                                dilate_radius=dilate_radius, trim=trim)

    initial_cost = float(_cost_of([xi0])[0])
    es = cma.CMAEvolutionStrategy(xi0.tolist(), sigma0, opts)
    history_cost = []
    history_iou = []
    while not es.stop():
        solutions = es.ask()
        costs = _cost_of(solutions).tolist()      # whole population scored in one batch
        es.tell(solutions, costs)
        best = float(min(costs))
        history_cost.append(best)
        history_iou.append(1.0 - best)
        if verbose:
            print(
                f"  [{label}] iter {es.countiter:4d}  "
                f"iou={1.0 - best:.4f}  "
                f"({es.countevals} evals, {time.time() - t0:.1f}s)"
            )

    best_xi = np.asarray(es.result.xbest, dtype=np.float32)
    best_T = se3.np_xi_to_matrix(best_xi)
    final_cost = float(_cost_of([best_xi])[0])
    kept_initial = False
    if initial_cost < final_cost:
        best_xi = xi0
        best_T = initial_T.astype(np.float32)
        final_cost = initial_cost
        kept_initial = True
    info = {
        "final_cost": float(final_cost),
        "initial_cost": float(initial_cost),
        "kept_initial": bool(kept_initial),
        "history": {"cost": history_cost, "iou": history_iou},
        "n_evals": int(es.countevals),
        "wall_time_s": time.time() - t0,
        "render_mode": "points",
    }
    return best_T, info


def point_cma_refine_fit(
    initial_T: np.ndarray,
    points_root_per_frame: np.ndarray,
    masks: list[np.ndarray],
    intr: Intrinsics,
    cfg: RefineConfig = RefineConfig(),
    *,
    verbose: bool = True,
    trim: float = 0.0,
) -> tuple[np.ndarray, dict]:
    small_masks, scale = _resize_masks(masks, cfg.refine_size)
    intr_small = intr.scaled(small_masks[0].shape[1], small_masks[0].shape[0]) \
        if scale < 1.0 else intr
    sigma_rot = (float(cfg.sigma_rot) if cfg.sigma_rot is not None
                 else max(float(cfg.lr) * 20.0, 0.02))
    sigma_trans = (float(cfg.sigma_trans) if cfg.sigma_trans is not None
                   else max(float(cfg.lr) * 5.0, 0.005))
    ignore = None
    if cfg.ignore_missing_gt:
        # Built at the SAME resolution the objective runs at, from the warm start.
        ignore, ig_stats = missing_gt_ignore_masks(
            points_root_per_frame, small_masks, intr_small, initial_T,
            min_frac=float(cfg.ignore_min_frac), fn_ratio=float(cfg.ignore_fn_ratio))
        if ig_stats["frames_with_ignore"] == 0:
            ignore = None
        elif verbose:
            print(f"[fit] mask gaps: ignoring {ig_stats['ignored_px']:,} px over "
                  f"{ig_stats['frames_with_ignore']}/{ig_stats['frames']} frame(s) "
                  f"— a large projected region with no mask and no uncovered mask "
                  f"beside it means SAM3 missed a part, not that the pose is wrong")
    return _run_cma(
        initial_T=initial_T,
        points_root_per_frame=points_root_per_frame,
        masks=small_masks,
        intr=intr_small,
        sigma_rot=sigma_rot,
        sigma_trans=sigma_trans,
        popsize=cfg.popsize,
        max_evals=cfg.n_iters,
        seed=cfg.seed,
        label="refine cma",
        verbose=verbose,
        trim=trim,
        group=cfg.group_mask,
        group_weight=float(cfg.group_weight),
        ignore=ignore,
    )


def _batch_dilate_square(pred, r):
    """Square (Chebyshev) dilation of a (K,H,W) bool stack, separable along rows then
    cols and vectorised over K. ORs shifts of the ORIGINAL along each axis (2 copies
    total), so cost is ~O(r) ORs rather than O(r) full copies."""
    r = int(r)
    out = pred.copy()
    for d in range(1, r + 1):
        out[:, d:] |= pred[:, :-d]; out[:, :-d] |= pred[:, d:]
    pred = out
    out = pred.copy()
    for d in range(1, r + 1):
        out[:, :, d:] |= pred[:, :, :-d]; out[:, :, :-d] |= pred[:, :, d:]
    return out


def _batch_iou_costs_cpu(poses, points_per_frame, masks, intr, dilate_radius=2, trim=0.0,
                         chunk=256, group=None, group_weight=0.0, ignore=None):
    """Score MANY poses at once (the screening stage). Batched projection + scatter +
    dilation + IoU, vectorised over poses and chunked to bound memory -- far faster
    than one Python call per pose. Matches ``_point_iou_cost`` up to the (equivalent)
    square dilation. Returns ``(K,)`` cost = ``1 - trimmed_mean_frame_IoU``."""
    poses = np.asarray(poses, np.float32)
    K = len(poses); F = len(masks); H, W = masks[0].shape
    gts = np.stack([(m > 0) for m in masks]).astype(bool)          # (F,H,W)
    R = poses[:, :3, :3]; t = poses[:, :3, 3]
    ious = np.empty((K, F), np.float64)
    covs = np.zeros((K, F), np.float64)
    if group is not None:
        group = np.asarray(group, bool)
    igs = None if ignore is None else [np.asarray(x, bool) for x in ignore]
    for s in range(0, K, chunk):
        e = min(s + chunk, K); kc = e - s
        Rk = R[s:e]; tk = t[s:e]
        for f in range(F):
            pts = points_per_frame[f]                              # (N,3)
            P = np.einsum('kni,kij->knj', pts[None] - tk[:, None, :], Rk)   # (kc,N,3)=(pts-t)@R
            Z = P[:, :, 2]; infront = Z > 1e-3
            Zc = np.where(infront, Z, 1.0)
            ui = np.rint(intr.fx * P[:, :, 0] / Zc + intr.cx).astype(np.int64)
            vi = np.rint(intr.fy * P[:, :, 1] / Zc + intr.cy).astype(np.int64)
            inside = infront & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
            pred = np.zeros((kc, H, W), bool)
            krep = np.broadcast_to(np.arange(kc)[:, None], ui.shape)
            pred[krep[inside], vi[inside], ui[inside]] = True
            if dilate_radius > 0:
                pred = _batch_dilate_square(pred, dilate_radius)
            g = gts[f][None]
            keep = None if igs is None else ~igs[f][None]
            if keep is None:
                inter = (pred & g).sum((1, 2)).astype(np.float64)
                union = (pred | g).sum((1, 2)).astype(np.float64)
            else:
                # Drop the "GT is missing here" pixels from the union only: the
                # projection is not credited for them, just not punished.
                inter = ((pred & g) & keep).sum((1, 2)).astype(np.float64)
                union = ((pred | g) & keep).sum((1, 2)).astype(np.float64)
            ious[s:e, f] = inter / np.maximum(union, 1.0)
            if group_weight > 0.0 and group is not None:
                # Same projection, restricted to the gripper columns: no extra
                # FK or projection cost, just a second scatter.
                predg = np.zeros((kc, H, W), bool)
                ins_g = inside & group[None, :]
                predg[krep[ins_g], vi[ins_g], ui[ins_g]] = True
                if dilate_radius > 0:
                    predg = _batch_dilate_square(predg, dilate_radius)
                if keep is None:
                    igp = (predg & g).sum((1, 2)).astype(np.float64)
                    ag = predg.sum((1, 2)).astype(np.float64)
                else:
                    igp = ((predg & g) & keep).sum((1, 2)).astype(np.float64)
                    ag = (predg & keep).sum((1, 2)).astype(np.float64)
                covs[s:e, f] = igp / np.maximum(ag, 1.0)
    if trim > 0.0 and F > 2:
        kk = int(round(float(trim) * F))
        if 0 < kk < F:
            ious = np.sort(ious, axis=1)[:, kk:]                   # drop worst-kk frames per pose
            covs = np.sort(covs, axis=1)[:, kk:]
    score = ious.mean(axis=1)
    if group_weight > 0.0 and group is not None:
        w = float(group_weight)
        score = (1.0 - w) * score + w * covs.mean(axis=1)
    return 1.0 - score


_OBJ_DEVICE = None   # torch device for the batched objective; set by fit_extrinsic (GPU if available)


def set_objective_device(device: str | torch.device | None) -> None:
    """Point the batched objective at a device (``None`` -> the numpy CPU path).

    :func:`fit_extrinsic` does this for its own run, but anything that drives
    :func:`point_cma_refine_fit` directly must call this first or the objective
    silently stays on CPU. That is not a small difference: 4000 coarse evaluations
    take ~2.9 s on a GPU and ~140 s in numpy, so a stage that forgot it looked like
    the optimiser was inherently slow.

    ``SPACES_FIT_CPU_OBJ=1`` forces the numpy path regardless.
    """
    global _OBJ_DEVICE
    _OBJ_DEVICE = (torch.device(device)
                   if (device is not None and torch.cuda.is_available()
                       and "cuda" in str(device)
                       and os.environ.get("SPACES_FIT_CPU_OBJ") != "1")
                   else None)


def _batch_iou_costs_gpu(poses, points_per_frame, masks, intr, dilate_radius, trim, device,
                         chunk=256, group=None, group_weight=0.0, ignore=None):
    """GPU version of the batched objective: project -> scatter-splat -> max-pool
    (square) dilation -> IoU, all on ``device`` and batched over poses x frames. Same
    objective as the CPU path, ~10x+ faster for the CMA population / screening.

    Carries both refinements of the plain objective: ``ignore`` (per-frame pixels
    where the MASK is missing a part, dropped from the union) and the gripper term
    (``group`` / ``group_weight``). The gripper splat reuses this projection, so it
    costs one extra scatter + max-pool, not a second projection."""
    dev = device
    poses_t = torch.as_tensor(np.asarray(poses, np.float32), device=dev)          # (K,4,4)
    pts = torch.as_tensor(np.asarray(points_per_frame, np.float32), device=dev)   # (F,N,3)
    gts = torch.as_tensor(np.stack([(m > 0) for m in masks]).astype(np.float32), device=dev)  # (F,H,W)
    K = poses_t.shape[0]; F, H, W = gts.shape
    fx, fy, cx, cy = float(intr.fx), float(intr.fy), float(intr.cx), float(intr.cy)
    r = int(dilate_radius)
    fidx = torch.arange(F, device=dev).view(1, F, 1)
    gbool = gts.unsqueeze(0) > 0.5                                                 # (1,F,H,W)
    keep = None
    if ignore is not None:
        ig = torch.as_tensor(np.stack([np.asarray(x, bool) for x in ignore]), device=dev)
        keep = (~ig).unsqueeze(0)                                                  # (1,F,H,W)
    gsel = None
    if group_weight > 0.0 and group is not None:
        gsel = torch.as_tensor(np.asarray(group, bool), device=dev).view(1, 1, -1)  # (1,1,N)
    out = torch.empty(K, device=dev)
    for s in range(0, K, chunk):
        e = min(s + chunk, K); kc = e - s
        R = poses_t[s:e, :3, :3]                                                  # (kc,3,3)
        t = poses_t[s:e, :3, 3].view(kc, 1, 1, 3)
        P = torch.einsum('kfni,kij->kfnj', pts.unsqueeze(0) - t, R)               # (kc,F,N,3)=(pts-t)@R
        Z = P[..., 2]; infront = Z > 1e-3
        Zc = torch.where(infront, Z, torch.ones_like(Z))
        ui = torch.round(fx * P[..., 0] / Zc + cx).long()
        vi = torch.round(fy * P[..., 1] / Zc + cy).long()
        valid = infront & (ui >= 0) & (ui < W) & (vi >= 0) & (vi < H)
        ui = ui.clamp_(0, W - 1); vi = vi.clamp_(0, H - 1)
        krow = torch.arange(kc, device=dev).view(kc, 1, 1)
        lin = ((krow * F + fidx) * H + vi) * W + ui                               # (kc,F,N)
        size = kc * F * H * W
        lin = torch.where(valid, lin, torch.full_like(lin, size))                 # invalid -> trash cell
        flat = torch.zeros(size + 1, device=dev)
        flat.scatter_(0, lin.reshape(-1), 1.0)
        grid = flat[:size].view(kc * F, 1, H, W)
        if r > 0:
            grid = torch.nn.functional.max_pool2d(grid, kernel_size=2 * r + 1, stride=1, padding=r)
        pred = grid.view(kc, F, H, W) > 0.5
        if keep is None:
            inter = (pred & gbool).sum(dim=(2, 3)).float()
            union = (pred | gbool).sum(dim=(2, 3)).float()
        else:
            inter = ((pred & gbool) & keep).sum(dim=(2, 3)).float()
            union = ((pred | gbool) & keep).sum(dim=(2, 3)).float()
        iou = inter / union.clamp(min=1.0)                                        # (kc,F)
        cov = None
        if gsel is not None:
            ling = torch.where(valid & gsel, lin, torch.full_like(lin, size))
            flatg = torch.zeros(size + 1, device=dev)
            flatg.scatter_(0, ling.reshape(-1), 1.0)
            gridg = flatg[:size].view(kc * F, 1, H, W)
            if r > 0:
                gridg = torch.nn.functional.max_pool2d(gridg, kernel_size=2 * r + 1,
                                                       stride=1, padding=r)
            predg = gridg.view(kc, F, H, W) > 0.5
            if keep is None:
                ig_i = (predg & gbool).sum(dim=(2, 3)).float()
                ag = predg.sum(dim=(2, 3)).float()
            else:
                ig_i = ((predg & gbool) & keep).sum(dim=(2, 3)).float()
                ag = (predg & keep).sum(dim=(2, 3)).float()
            cov = ig_i / ag.clamp(min=1.0)                                        # (kc,F)
        if trim > 0.0 and F > 2:
            kk = int(round(float(trim) * F))
            if 0 < kk < F:
                iou = torch.sort(iou, dim=1).values[:, kk:]
                if cov is not None:
                    cov = torch.sort(cov, dim=1).values[:, kk:]
        score = iou.mean(dim=1)
        if cov is not None:
            w = float(group_weight)
            score = (1.0 - w) * score + w * cov.mean(dim=1)
        out[s:e] = 1.0 - score
    return out.detach().cpu().numpy()


def _batch_iou_costs(poses, points_per_frame, masks, intr, dilate_radius=2, trim=0.0,
                     chunk=256, group=None, group_weight=0.0, ignore=None):
    """Score many poses at once. Dispatches to the GPU when a CUDA device is
    configured (``_OBJ_DEVICE``); GPU errors fall back to the numpy CPU path."""
    dev = _OBJ_DEVICE
    if dev is not None and getattr(dev, "type", "cpu") == "cuda":
        try:
            return _batch_iou_costs_gpu(poses, points_per_frame, masks, intr,
                                        dilate_radius, trim, dev, chunk,
                                        group=group, group_weight=group_weight,
                                        ignore=ignore)
        except Exception as exc:               # never let a GPU issue break the fit
            print(f"  [fit] GPU objective failed ({exc!r}); falling back to CPU")
    return _batch_iou_costs_cpu(poses, points_per_frame, masks, intr, dilate_radius, trim,
                                chunk, group=group, group_weight=group_weight, ignore=ignore)


def _subsample_points(pts_per_frame, target):
    """Evenly subsample robot points to at most ``target`` per frame. Point counts
    far above the mask resolution only cost time -- a 160-px silhouette is fully
    described by a few hundred points, not the ~10k that FK produces -- so capping
    them is the main single-threaded speedup and barely changes the IoU."""
    pts_per_frame = np.asarray(pts_per_frame)
    N = pts_per_frame.shape[1]
    if int(target) <= 0 or N <= int(target):
        return np.ascontiguousarray(pts_per_frame)
    idx = np.linspace(0, N - 1, int(target)).astype(np.int64)
    return np.ascontiguousarray(pts_per_frame[:, idx])


def fit_extrinsic(
    model: URDFModel,
    joint_name_to_idx: dict[str, int],
    joints_all: np.ndarray,
    masks_all: list[np.ndarray],
    intr: Intrinsics,
    *,
    selected_indices: list[int],
    initial_T: np.ndarray,
    refine_cfg: RefineConfig | None = None,
    n_points_per_link: int = 2000,
    device: str | torch.device = "cpu",
    gripper_weight: float = 0.0,
    gripper_link_re: str = r"(?i)(robotiq|gripper|finger|knuckle|pad|hand)",
    ignore_missing_gt: bool = True,
    verbose: bool = True,
) -> dict:
    """CMA-ES **finetune** of a hand-picked camera pose.

    ``initial_T`` is required: this fitter has exactly one mode, refining a warm
    start (normally a PnP pose clicked in :mod:`spaces.extrinsic.gui_web`) against
    the SAM3 masks. Automatic cold-start search was removed — on real DROID views
    roughly half of each ``"robotic arm"`` mask is the mounting rail and the
    operator, and no silhouette search reliably finds the right basin through
    that, so a blind fit produced confidently wrong extrinsics. A human pick plus
    this refinement is dependable.

    The objective is the mean **hard silhouette IoU** between the URDF's projected
    point splat and the masks, optimised by local CMA-ES (see
    :func:`point_cma_refine_fit`).
    """
    if initial_T is None:
        raise ValueError(
            "fit_extrinsic requires a warm start (initial_T). Pick one in the "
            "browser GUI (spaces.extrinsic.gui_web) or pass --init_T_json."
        )
    refine_cfg = refine_cfg or RefineConfig()
    refine_cfg = replace(refine_cfg, ignore_missing_gt=bool(ignore_missing_gt))
    # Objective (project/splat/IoU) runs on the GPU when --device is cuda -- this is
    # safe because the fit is single-process/single-threaded (no fork). FK stays on
    # CPU. Set SPACES_FIT_CPU_OBJ=1 to force the numpy objective.
    set_objective_device(device)
    if not model.link_points:
        sample_link_points(model, n_points_per_link=n_points_per_link, verbose=verbose)

    # Run FK on CPU: the fit is CPU/numpy-bound after this step. GPU FK on a dozen
    # frames gives no measurable speedup, so ``device`` is intentionally ignored
    # here (it still selects the device for the batched IoU objective above).
    fk_device = torch.device("cpu")
    plan = build_fk_plan(model, joint_name_to_idx, device=fk_device)
    q = torch.tensor(joints_all[selected_indices], dtype=torch.float32, device=fk_device)
    with torch.no_grad():
        transforms = forward_kinematics(plan, q)
        points_root = transform_points_to_root(plan, transforms).detach().cpu().numpy()
    sel_masks = [masks_all[i] for i in selected_indices]

    # Which columns of the flattened point array belong to the gripper.
    # transform_points_to_root concatenates plan["link_points"] in dict order, so
    # the offsets are just the running lengths.
    if gripper_weight > 0.0:
        import re as _re
        pat = _re.compile(gripper_link_re)
        flags, hit = [], []
        for name, pts_h in plan["link_points"].items():
            is_grip = bool(pat.search(name))
            flags.append(np.full(int(pts_h.shape[0]), is_grip, dtype=bool))
            if is_grip:
                hit.append(name)
        gmask = np.concatenate(flags) if flags else None
        if gmask is None or not gmask.any():
            if verbose:
                print(f"[fit] gripper_weight={gripper_weight} ignored: no link matched "
                      f"{gripper_link_re!r}")
            gmask, gripper_weight = None, 0.0
        elif verbose:
            print(f"[fit] gripper term: weight={gripper_weight:g}, "
                  f"{int(gmask.sum()):,}/{gmask.size:,} points over {len(hit)} link(s)")
        refine_cfg = replace(refine_cfg, group_weight=float(gripper_weight),
                             group_mask=gmask)

    T_init = np.asarray(initial_T, dtype=np.float32)
    iou_init = float(1.0 - _point_iou_cost(
        se3.np_matrix_to_xi(T_init), points_root, sel_masks, intr))
    if verbose:
        print(f"\n[fit] warm start: mean IoU = {iou_init:.4f}")
        print(f"[fit] CMA-ES finetune (evals={refine_cfg.n_iters}, "
              f"lr={refine_cfg.lr}, size={refine_cfg.refine_size})")

    T_final, refine_info = point_cma_refine_fit(
        T_init, points_root, sel_masks, intr, refine_cfg, verbose=verbose,
    )

    final_cost_full = _point_iou_cost(
        se3.np_matrix_to_xi(T_final.astype(np.float32)),
        points_root,
        sel_masks,
        intr,
    )
    iou_final = float(1.0 - final_cost_full)
    # The refiner already keeps the warm start when CMA-ES cannot beat it
    # (``kept_initial``); surface that so the operator can see whether their pick
    # was improved or merely confirmed.
    if verbose:
        kept = refine_info.get("kept_initial")
        obj_i = 1.0 - float(refine_info["initial_cost"])
        obj_f = 1.0 - float(refine_info["final_cost"])
        print(f"[fit] finetune: IoU {iou_init:.4f} -> {iou_final:.4f} "
              f"({'kept the warm start' if kept else 'improved'})")
        if float(refine_cfg.group_weight) > 0.0:
            # With the gripper term the OBJECTIVE is what is accepted or rejected,
            # so plain mean IoU can dip slightly while the fit is better overall:
            # that dip is the arm giving up a little to place the gripper right.
            print(f"[fit] objective (IoU + {refine_cfg.group_weight:g}x gripper): "
                  f"{obj_i:.4f} -> {obj_f:.4f}"
                  + ("" if kept else
                     f"   [plain IoU {iou_final - iou_init:+.4f}]"))

    return {
        "T_cam_in_root": T_final.astype(np.float32),
        "T_init": T_init.astype(np.float32),
        "iou_init": iou_init,
        "iou_final": iou_final,
        "iou_stage": float(1.0 - refine_info["final_cost"]),
        "final_cost_full": float(final_cost_full),
        "kept_initial": bool(refine_info.get("kept_initial", False)),
        # What was actually optimised and accepted (equals iou_* when the gripper
        # term is off). iou_* stay PLAIN mean IoU so they remain comparable with
        # the reuse gate's reference and with older fits.
        "objective_init": float(1.0 - refine_info["initial_cost"]),
        "objective_final": float(1.0 - refine_info["final_cost"]),
        "gripper_weight": float(refine_cfg.group_weight),
        "refine_info": refine_info,
        "selected_indices": list(selected_indices),
        "refine_backend": "points_cma",
    }
