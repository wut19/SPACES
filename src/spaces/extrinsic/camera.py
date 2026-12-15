"""
Pinhole camera + projection utilities.

Camera convention: **OpenCV** (x-right, y-down, z-forward). A 3D point
``P`` in the URDF-root frame is transformed by ``T_cam_in_root`` *inverse*
to land in the camera frame::

    P_cam = T_root_in_cam @ P_root = inv(T_cam_in_root) @ P_root

then projected with intrinsics K::

    u = fx * X/Z + cx
    v = fy * Y/Z + cy

The extrinsic stored throughout the codebase is **T_cam_in_root**
(camera pose in the URDF root frame), since that's the conceptually
natural quantity to optimize and to ship to downstream renderers.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import torch

from . import se3


@dataclass
class Intrinsics:
    """Pinhole intrinsics, in pixels."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_json(cls, path: str) -> "Intrinsics":
        with open(path, "r") as f:
            d = json.load(f)
        if "image_width" in d:
            w, h = d["image_width"], d["image_height"]
        elif "width" in d:
            w, h = d["width"], d["height"]
        else:
            raise ValueError(f"Intrinsics JSON missing width/height: {path}")
        return cls(fx=float(d["fx"]), fy=float(d["fy"]),
                   cx=float(d["cx"]), cy=float(d["cy"]),
                   width=int(w), height=int(h))

    @classmethod
    def from_K(cls, K: np.ndarray, width: int, height: int) -> "Intrinsics":
        return cls(fx=float(K[0, 0]), fy=float(K[1, 1]),
                   cx=float(K[0, 2]), cy=float(K[1, 2]),
                   width=int(width), height=int(height))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx],
                         [0, self.fy, self.cy],
                         [0,        0,        1]], dtype=np.float32)

    def scaled(self, target_w: int, target_h: int) -> "Intrinsics":
        sx = target_w / float(self.width)
        sy = target_h / float(self.height)
        return Intrinsics(self.fx * sx, self.fy * sy,
                          self.cx * sx, self.cy * sy,
                          target_w, target_h)


def project_points_torch(
    points_root: torch.Tensor,           # (..., N, 3) in URDF root frame
    T_cam_in_root: torch.Tensor,         # (4, 4) — extrinsic being optimized
    intr: Intrinsics,
    z_clip_min: float = 1e-3,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Project 3D points into image (u, v).

    Returns
    -------
    uv      : (..., N, 2) pixel coordinates (float).
    in_front: (..., N)    bool — whether each point lies in front of the camera.

    Notes
    -----
    * Differentiable w.r.t. ``T_cam_in_root`` and ``points_root``.
    * Points with ``z <= z_clip_min`` get ``uv = (-1, -1)`` (off-image) so
      downstream rasterisation/sampling won't fetch garbage; ``in_front`` is
      returned so loss functions can mask them out cleanly.
    """
    T_root_in_cam = se3.invert_se3(T_cam_in_root)
    R = T_root_in_cam[:3, :3]
    t = T_root_in_cam[:3, 3]

    P = points_root @ R.transpose(-1, -2) + t   # (..., N, 3)
    X, Y, Z = P.unbind(dim=-1)

    in_front = Z > z_clip_min
    Z_safe = torch.where(in_front, Z, torch.ones_like(Z))

    u = intr.fx * X / Z_safe + intr.cx
    v = intr.fy * Y / Z_safe + intr.cy

    u = torch.where(in_front, u, torch.full_like(u, -1.0))
    v = torch.where(in_front, v, torch.full_like(v, -1.0))
    uv = torch.stack([u, v], dim=-1)
    return uv, in_front


def project_points_numpy(
    points_root: np.ndarray,            # (N, 3)
    T_cam_in_root: np.ndarray,          # (4, 4)
    intr: Intrinsics,
    z_clip_min: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """NumPy mirror used by the CMA-ES coarse stage (no autograd needed).

    Written with dispatcher-free array ops (no ``np.stack``/``np.where``/
    ``np.linalg.inv`` in the hot path) so it is safe to call concurrently from many
    threads: numpy's ``__array_function__`` dispatch is not thread-safe under heavy
    contention and can corrupt interpreter state (observed as a spurious ``hasattr``
    TypeError inside ``np.stack``). The camera extrinsic is a rigid transform, so its
    inverse is computed directly (also a small speedup)."""
    R_wc = T_cam_in_root[:3, :3]
    t_wc = T_cam_in_root[:3, 3]
    P = (points_root - t_wc) @ R_wc              # root -> camera frame (rigid inverse)
    Z = P[:, 2]
    in_front = Z > z_clip_min
    Zc = Z.copy()
    Zc[~in_front] = 1.0                          # in place of np.where (dispatched)
    uv = np.empty((P.shape[0], 2), dtype=np.float32)
    uv[:, 0] = intr.fx * P[:, 0] / Zc + intr.cx  # in place of np.stack (dispatched)
    uv[:, 1] = intr.fy * P[:, 1] / Zc + intr.cy
    return uv, in_front
