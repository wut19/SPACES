"""
SE(3) Lie-group utilities for camera-extrinsic optimization.

Conventions
-----------
* Rotations are stored as a 3-vector ``rotvec = theta * axis`` (Rodrigues axis-angle).
* Translations are a plain 3-vector.
* A pose ``xi ∈ R^6`` packs ``(rotvec, translation)``.
* SE(3) is materialised on demand as a 4×4 ``T = [R t; 0 1]``.

Everything is fully differentiable with PyTorch autograd.
"""

from __future__ import annotations

import numpy as np
import torch


_EPS = 1e-8


def axis_angle_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """Rodrigues formula. ``rotvec`` may be shape (..., 3)."""
    theta = torch.linalg.norm(rotvec, dim=-1, keepdim=True).clamp(min=_EPS)
    axis = rotvec / theta
    x, y, z = axis.unbind(dim=-1)
    c = torch.cos(theta).squeeze(-1)
    s = torch.sin(theta).squeeze(-1)
    C = 1.0 - c

    R = torch.stack([
        c + x * x * C,         x * y * C - z * s,     x * z * C + y * s,
        y * x * C + z * s,     c + y * y * C,         y * z * C - x * s,
        z * x * C - y * s,     z * y * C + x * s,     c + z * z * C,
    ], dim=-1).reshape(*rotvec.shape[:-1], 3, 3)
    return R


def matrix_to_axis_angle(R: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`axis_angle_to_matrix`. Returns a 3-vector ``theta * axis``."""
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]
    cos_theta = ((trace - 1.0) / 2.0).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
    theta = torch.acos(cos_theta)
    sin_theta = torch.sin(theta).clamp(min=_EPS)
    axis = torch.stack([
        R[..., 2, 1] - R[..., 1, 2],
        R[..., 0, 2] - R[..., 2, 0],
        R[..., 1, 0] - R[..., 0, 1],
    ], dim=-1) / (2.0 * sin_theta).unsqueeze(-1)
    return axis * theta.unsqueeze(-1)


def xi_to_matrix(xi: torch.Tensor) -> torch.Tensor:
    """Pack ``(rotvec, t) -> 4×4`` SE(3) matrix. ``xi`` shape (..., 6)."""
    rotvec, t = xi[..., :3], xi[..., 3:]
    R = axis_angle_to_matrix(rotvec)
    out = torch.zeros(*xi.shape[:-1], 4, 4, dtype=xi.dtype, device=xi.device)
    out[..., :3, :3] = R
    out[..., :3, 3] = t
    out[..., 3, 3] = 1.0
    return out


def matrix_to_xi(T: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`xi_to_matrix`."""
    rotvec = matrix_to_axis_angle(T[..., :3, :3])
    t = T[..., :3, 3]
    return torch.cat([rotvec, t], dim=-1)


def invert_se3(T: torch.Tensor) -> torch.Tensor:
    """Inverse of an SE(3) matrix (transpose-rotation trick)."""
    R = T[..., :3, :3]
    t = T[..., :3, 3:4]
    Rt = R.transpose(-1, -2)
    out = torch.zeros_like(T)
    out[..., :3, :3] = Rt
    out[..., :3, 3:4] = -Rt @ t
    out[..., 3, 3] = 1.0
    return out


def random_xi(rotvec_scale: float = 0.5, t_scale: float = 0.5,
              seed: int | None = None, device: str = "cpu") -> torch.Tensor:
    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)
    rv = torch.randn(3, generator=g, device=device) * rotvec_scale
    t = torch.randn(3, generator=g, device=device) * t_scale
    return torch.cat([rv, t], dim=-1)


# ------------------------------------------------------------------
# Numpy mirrors (used by CMA-ES coarse search, which doesn't need autograd)
# ------------------------------------------------------------------

def np_xi_to_matrix(xi: np.ndarray) -> np.ndarray:
    rotvec = xi[:3]
    t = xi[3:]
    theta = float(np.linalg.norm(rotvec))
    if theta < _EPS:
        R = np.eye(3, dtype=xi.dtype)
    else:
        axis = rotvec / theta
        K = np.array([
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ], dtype=xi.dtype)
        R = np.eye(3, dtype=xi.dtype) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)
    T = np.eye(4, dtype=xi.dtype)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def np_matrix_to_xi(T: np.ndarray) -> np.ndarray:
    R = T[:3, :3]
    t = T[:3, 3]
    cos_theta = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0 + 1e-7, 1.0 - 1e-7))
    theta = float(np.arccos(cos_theta))
    if theta < _EPS:
        rotvec = np.zeros(3, dtype=T.dtype)
    else:
        sin_theta = max(np.sin(theta), _EPS)
        axis = np.array([
            R[2, 1] - R[1, 2],
            R[0, 2] - R[2, 0],
            R[1, 0] - R[0, 1],
        ], dtype=T.dtype) / (2.0 * sin_theta)
        rotvec = axis * theta
    return np.concatenate([rotvec, t]).astype(T.dtype)
