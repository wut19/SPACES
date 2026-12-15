"""
Two silhouette renderers, both keyed off a *point cloud* representation
of the robot (no triangle rasterisation):

* :func:`splat_points_hard` — fast NumPy hard mask via 1- or 2-pixel
  blob dilation; used by the CMA-ES coarse search.
* :func:`splat_points_soft` — differentiable bilinear scatter in
  PyTorch; used by Adam refinement.

A point cloud is plenty for silhouette matching when the robot is
densely sampled (a few hundred to a few thousand points per link).
The pure-point representation also dodges the need for soft-triangle
rasterisation libraries like PyTorch3D / nvdiffrast.
"""

from __future__ import annotations

import numpy as np
import torch


# ──────────────────────────────────────────────────────────────────
# Hard (NumPy / OpenCV-style) splat for coarse search
# ──────────────────────────────────────────────────────────────────

def splat_points_hard(uv: np.ndarray,
                      in_front: np.ndarray,
                      H: int, W: int,
                      dilate_radius: int = 2) -> np.ndarray:
    """Rasterise points into a binary mask, then morphologically dilate.

    Parameters
    ----------
    uv          : (N, 2) pixel coords (float).
    in_front    : (N,)   bool — keep only points in front of camera.
    H, W        : image size.
    dilate_radius : pixels to dilate (Chebyshev). 2 ≈ a small disc.

    Returns
    -------
    mask : (H, W) uint8 with values in {0, 1}.
    """
    mask = np.zeros((H, W), dtype=np.uint8)
    keep = in_front & np.isfinite(uv).all(axis=-1)
    if not keep.any():
        return mask
    u = np.rint(uv[keep, 0]).astype(np.int32)
    v = np.rint(uv[keep, 1]).astype(np.int32)
    inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    mask[v[inside], u[inside]] = 1
    if dilate_radius > 0:
        # Cheap Chebyshev dilation: max-pool by hand with cv2 if available.
        try:
            import cv2
            k = 2 * dilate_radius + 1
            kernel = np.ones((k, k), dtype=np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        except ImportError:
            # Numpy fallback: dilate by repeated 4-neighbor max.
            for _ in range(dilate_radius):
                shifted = np.zeros_like(mask)
                shifted[:-1] |= mask[1:]
                shifted[1:]  |= mask[:-1]
                shifted[:, :-1] |= mask[:, 1:]
                shifted[:, 1:]  |= mask[:, :-1]
                mask = mask | shifted
    return mask


# ──────────────────────────────────────────────────────────────────
# Soft (PyTorch) splat for gradient-based refinement
# ──────────────────────────────────────────────────────────────────

def splat_points_soft(uv: torch.Tensor,
                      in_front: torch.Tensor,
                      H: int, W: int,
                      *,
                      strength: float = 4.0) -> torch.Tensor:
    """Bilinear scatter of points → (H, W) soft mask in [0, 1].

    Gradient flows through the bilinear *weights* (which are smooth in
    ``uv``). The integer indices come from ``floor`` and are themselves
    non-differentiable, but this is standard practice for differentiable
    splatting and produces a useful local gradient signal.

    The final mask is squashed via ``1 - exp(-strength * density)`` so
    even a single point per pixel saturates the mask near 1. Without a
    ``strength > 1`` multiplier, regions with ~1 pt/pixel only reach
    ``1 - 1/e ≈ 0.63`` which caps IoU.

    Parameters
    ----------
    uv       : (N, 2) float; columns = (u, v) in pixel coords.
    in_front : (N,)   bool.
    H, W     : int.
    strength : float — squash gain. 4.0 means density 1 pt/px → mask ≈ 0.98.

    Returns
    -------
    soft_mask : (H, W) float tensor in [0, 1].
    """
    device = uv.device
    dtype = uv.dtype

    u = uv[..., 0]
    v = uv[..., 1]
    valid = in_front & (u > -1.0) & (u < W) & (v > -1.0) & (v < H)
    if not bool(valid.any()):
        return torch.zeros(H, W, dtype=dtype, device=device)

    u = u[valid]
    v = v[valid]

    u0 = u.floor().long().clamp(0, W - 2)
    v0 = v.floor().long().clamp(0, H - 2)
    wu = (u - u0.float()).clamp(0.0, 1.0)
    wv = (v - v0.float()).clamp(0.0, 1.0)

    # One fused scatter_add: stack 4 corners' (flat_idx, weight) pairs.
    # Flat index = v * W + u for an (H, W) image.
    flat_00 = v0 * W + u0
    flat_01 = v0 * W + (u0 + 1)
    flat_10 = (v0 + 1) * W + u0
    flat_11 = (v0 + 1) * W + (u0 + 1)
    w_00 = (1.0 - wu) * (1.0 - wv)
    w_01 = (      wu) * (1.0 - wv)
    w_10 = (1.0 - wu) * (      wv)
    w_11 = (      wu) * (      wv)

    flat_idx = torch.cat([flat_00, flat_01, flat_10, flat_11], dim=0)
    weights  = torch.cat([w_00,    w_01,    w_10,    w_11   ], dim=0)

    flat = torch.zeros(H * W, dtype=dtype, device=device)
    flat = flat.scatter_add(0, flat_idx, weights)
    img = flat.view(H, W)
    return 1.0 - torch.exp(-strength * img)


# ──────────────────────────────────────────────────────────────────
# Convenience: AABB of projected points (for coarse-init heuristic)
# ──────────────────────────────────────────────────────────────────

def projected_bbox(uv: np.ndarray, in_front: np.ndarray
                   ) -> tuple[float, float, float, float] | None:
    """Tight 2D bbox ``(u_min, v_min, u_max, v_max)`` of in-frame points."""
    keep = in_front & np.isfinite(uv).all(axis=-1)
    if not keep.any():
        return None
    u = uv[keep, 0]
    v = uv[keep, 1]
    return float(u.min()), float(v.min()), float(u.max()), float(v.max())
