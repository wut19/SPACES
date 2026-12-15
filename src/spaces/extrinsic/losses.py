"""
Silhouette-matching losses for the extrinsic fitter.

We use **three complementary terms**, each cheap to compute:

* ``dt_inside_loss`` — for each projected point ``(u, v)``, bilinearly
  sample the **distance transform of the outside of the GT mask**.
  Zero inside the mask, grows linearly outside. Gives a long-range,
  smooth gradient that "pulls" predicted points toward the GT silhouette
  even when there's no overlap. Differentiable w.r.t. ``uv``.

* ``coverage_loss`` — average over GT-mask pixels of the L2 distance to
  the nearest predicted point. Penalises GT regions that no predicted
  point covers (prevents the prediction collapsing to a sub-region).
  Uses a precomputed list of GT pixel coords + soft-min over points.

* ``iou_loss`` — ``1 - soft_iou(splat, gt_mask)``. The classic
  silhouette metric; useful as a final sanity / progress signal.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt


# ──────────────────────────────────────────────────────────────────
# GT-mask preprocessing
# ──────────────────────────────────────────────────────────────────

def compute_distance_fields(gt_mask: np.ndarray, max_dt: float = 60.0) -> dict:
    """Pre-compute the per-frame quantities a loss needs from a GT mask.

    Parameters
    ----------
    gt_mask : (H, W) bool / uint8.
    max_dt  : clip the distance-transform values to this many pixels —
              keeps gradients well-behaved for points far from the mask.

    Returns
    -------
    dict with:
      - ``dt_outside`` : (H, W) float32 — DT of ``~gt_mask``, clipped.
      - ``mask_pixels``: (M, 2) float32 — pixel coords (u, v) of GT mask cells
                         (subsampled to <= 4096 entries).
      - ``area``       : int — number of mask pixels.
    """
    gt = (gt_mask > 0).astype(np.uint8)
    outside = (gt == 0)
    if outside.all():
        H, W = gt.shape
        return {
            "dt_outside": np.full((H, W), max_dt, dtype=np.float32),
            "mask_pixels": np.zeros((0, 2), dtype=np.float32),
            "area": 0,
        }
    dt = distance_transform_edt(outside).astype(np.float32)
    np.minimum(dt, max_dt, out=dt)

    # Subsample GT-mask pixel coords for the coverage loss (Chamfer-A).
    ys, xs = np.where(gt > 0)
    M = ys.size
    cap = 4096
    if M > cap:
        idx = np.random.default_rng(0).choice(M, size=cap, replace=False)
        ys, xs = ys[idx], xs[idx]
    mask_pixels = np.stack([xs, ys], axis=-1).astype(np.float32)  # (M, 2): (u, v)

    return {"dt_outside": dt, "mask_pixels": mask_pixels, "area": int(M)}


# ──────────────────────────────────────────────────────────────────
# Bilinear sampling utility (no torch.nn.functional.grid_sample needed)
# ──────────────────────────────────────────────────────────────────

def bilinear_sample(field: torch.Tensor, uv: torch.Tensor, fill: float = 0.0
                    ) -> torch.Tensor:
    """Sample (H, W) ``field`` at ``uv`` (N, 2) using bilinear interp.

    ``uv = (u, v)`` are pixel coordinates (column, row). Out-of-bounds
    samples return ``fill``.

    Returns
    -------
    (N,) tensor of sampled values; differentiable w.r.t. ``uv``.
    """
    H, W = field.shape
    u = uv[..., 0]
    v = uv[..., 1]
    in_img = (u >= 0) & (u <= W - 1) & (v >= 0) & (v <= H - 1)
    u_c = u.clamp(0.0, W - 1.0001)
    v_c = v.clamp(0.0, H - 1.0001)
    u0 = u_c.floor().long()
    v0 = v_c.floor().long()
    u1 = u0 + 1
    v1 = v0 + 1
    wu = u_c - u0.float()
    wv = v_c - v0.float()

    f00 = field[v0, u0]
    f01 = field[v0, u1]
    f10 = field[v1, u0]
    f11 = field[v1, u1]
    out = (1 - wu) * (1 - wv) * f00 + wu * (1 - wv) * f01 \
        + (1 - wu) * wv * f10 + wu * wv * f11
    return torch.where(in_img, out, torch.full_like(out, fill))


# ──────────────────────────────────────────────────────────────────
# Losses
# ──────────────────────────────────────────────────────────────────

def dt_inside_loss(uv: torch.Tensor,
                   in_front: torch.Tensor,
                   dt_outside: torch.Tensor) -> torch.Tensor:
    """Pull predicted points into the GT silhouette via DT(outside).

    ``dt_outside`` is the (H, W) torch tensor pre-computed from
    :func:`compute_distance_fields`.
    """
    valid = in_front
    n = max(int(valid.sum().item()), 1)
    sampled = bilinear_sample(dt_outside, uv, fill=float(dt_outside.max().item()))
    # Zero-out off-camera points so they don't dominate.
    sampled = torch.where(valid, sampled, torch.zeros_like(sampled))
    return sampled.sum() / n


def coverage_loss(uv: torch.Tensor,
                  in_front: torch.Tensor,
                  mask_pixels: torch.Tensor,
                  *,
                  max_gt_samples: int = 256,
                  max_pred_samples: int = 1024) -> torch.Tensor:
    """For each GT-mask pixel, distance to the nearest predicted point.

    Uses plain ``torch.min`` along the predicted-points axis; PyTorch's
    autograd routes the gradient through the argmin point per GT pixel,
    which is exactly the Chamfer-A gradient.

    Both the GT pixels and the predicted points are randomly subsampled
    to keep the O(M·P) cdist cheap on CPU.
    """
    if mask_pixels.shape[0] == 0:
        return uv.new_zeros(())

    pts = uv[in_front]
    if pts.shape[0] == 0:
        return uv.new_tensor(50.0)

    if pts.shape[0] > max_pred_samples:
        idx = torch.randint(0, pts.shape[0], (max_pred_samples,), device=pts.device)
        pts = pts[idx]
    if mask_pixels.shape[0] > max_gt_samples:
        idx = torch.randint(0, mask_pixels.shape[0], (max_gt_samples,),
                            device=mask_pixels.device)
        gt = mask_pixels[idx]
    else:
        gt = mask_pixels

    d = torch.cdist(gt, pts)                          # (m, P)
    min_d, _ = d.min(dim=-1)                          # (m,)
    return min_d.mean()


def soft_iou(soft_mask: torch.Tensor, gt_mask: torch.Tensor) -> torch.Tensor:
    """Differentiable Jaccard. Both inputs (H, W) in [0, 1]."""
    inter = (soft_mask * gt_mask).sum()
    union = soft_mask.sum() + gt_mask.sum() - inter
    return inter / (union + 1e-6)


def iou_hard(pred: np.ndarray, gt: np.ndarray) -> float:
    """Pure-NumPy IoU on binary masks (used inside the CMA-ES cost)."""
    p = pred.astype(bool)
    g = gt.astype(bool)
    inter = (p & g).sum()          # & / | are ufuncs (thread-safe); avoid np.logical_*
    union = (p | g).sum()
    if union == 0:
        return 1.0 if inter == 0 else 0.0
    return float(inter) / float(union)
