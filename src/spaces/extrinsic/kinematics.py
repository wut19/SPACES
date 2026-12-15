"""
Differentiable forward kinematics over a parsed :class:`URDFModel`.

The whole-robot world transform of each link is built from the chain of
joint origins and actuated joint values. Everything stays in PyTorch so
gradients flow into either the joint values *or* the points themselves
if needed (we typically don't need gradient w.r.t. joints — they're
known per-frame).

Inputs
------
* ``model`` (URDFModel) — parsed URDF with sampled per-link points.
* ``joint_name_to_idx`` — mapping from URDF joint name → column index in
  the user's joint-angle array (length = number of *actuated* joints).
  Joints not listed default to 0 with a warning.
* Per-frame joint angles ``q`` of shape ``(B, n_actuated_used)`` (rad
  for revolute/continuous, meters for prismatic).

Outputs
-------
* ``transforms`` — dict ``link_name -> (B, 4, 4)`` SE(3) in the root-link frame.
* ``points_root`` — ``(B, N_total, 3)`` all sampled points stacked, expressed
  in the **root-link** frame (suitable as input to ``camera.project_points_torch``).
"""

from __future__ import annotations

import warnings

import numpy as np
import torch

from .se3 import axis_angle_to_matrix
from .urdf_loader import URDFModel, origin_to_matrix


def _axis_angle_rotation(axis: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """``axis`` (3,) constant, ``theta`` (B,) variable — returns (B, 3, 3)."""
    rotvec = axis.view(1, 3) * theta.view(-1, 1)
    return axis_angle_to_matrix(rotvec)


def build_fk_plan(model: URDFModel,
                  joint_name_to_idx: dict[str, int],
                  device: str | torch.device = "cuda") -> dict:
    """Pre-compute static tensors so per-batch FK is a tight loop.

    URDF ``<mimic>`` tags are resolved here: a mimicked joint does *not*
    consume a column of the user's joint vector; instead at FK time it
    reads its source joint's value and applies ``multiplier * q + offset``.

    Returns a dict the FK function consumes.
    """
    device = torch.device(device)

    # Per-joint constant transforms (joint origin).
    Ts_origin = []                # list of (4, 4) tensors
    axes = []                     # list of (3,)
    is_actuated = []              # list[bool]
    is_prismatic = []
    joint_idx_for_q = []          # which column in q to use, or -1 if fixed
    mimic_mult = []               # multiplier on q-value (1.0 if not mimicked)
    mimic_offset = []             # offset added (0.0 if not mimicked)
    parents = []                  # parent link name
    children = []                 # child link name

    for j in model.joints:
        T_origin = torch.tensor(origin_to_matrix(j.origin_xyz, j.origin_rpy),
                                dtype=torch.float32, device=device)
        Ts_origin.append(T_origin)
        axes.append(torch.tensor(j.axis, dtype=torch.float32, device=device))
        parents.append(j.parent_link)
        children.append(j.child_link)

        if j.type in ("revolute", "continuous", "prismatic"):
            is_actuated.append(True)
            is_prismatic.append(j.type == "prismatic")

            if j.is_mimicked:
                # Look up the source joint's column.
                src_name = j.mimic_joint
                if src_name in joint_name_to_idx:
                    joint_idx_for_q.append(joint_name_to_idx[src_name])
                    mimic_mult.append(float(j.mimic_multiplier))
                    mimic_offset.append(float(j.mimic_offset))
                else:
                    warnings.warn(
                        f"Mimic source {src_name!r} for joint {j.name!r} "
                        "not in joint_name_to_idx; treating as 0."
                    )
                    joint_idx_for_q.append(-1)
                    mimic_mult.append(1.0)
                    mimic_offset.append(0.0)
            elif j.name in joint_name_to_idx:
                joint_idx_for_q.append(joint_name_to_idx[j.name])
                mimic_mult.append(1.0)
                mimic_offset.append(0.0)
            else:
                warnings.warn(
                    f"Actuated joint {j.name!r} not in joint_name_to_idx "
                    "(and no mimic tag); treating as 0."
                )
                joint_idx_for_q.append(-1)
                mimic_mult.append(1.0)
                mimic_offset.append(0.0)
        else:
            is_actuated.append(False)
            is_prismatic.append(False)
            joint_idx_for_q.append(-1)
            mimic_mult.append(1.0)
            mimic_offset.append(0.0)

    # Per-link constant point clouds in link-local frame.
    link_points = {}     # link name -> (P_l, 4) tensor (homogeneous)
    link_n_points = {}   # link name -> P_l
    for name, pts in model.link_points.items():
        pts_h = np.concatenate(
            [pts, np.ones((pts.shape[0], 1), dtype=np.float32)], axis=1,
        )
        link_points[name] = torch.tensor(pts_h, dtype=torch.float32, device=device)
        link_n_points[name] = pts.shape[0]

    return {
        "device": device,
        "Ts_origin": Ts_origin,
        "axes": axes,
        "is_actuated": is_actuated,
        "is_prismatic": is_prismatic,
        "joint_idx_for_q": joint_idx_for_q,
        "mimic_mult": mimic_mult,
        "mimic_offset": mimic_offset,
        "parents": parents,
        "children": children,
        "root_link": model.root_link,
        "all_links": list(model.links.keys()),
        "link_points": link_points,
        "link_n_points": link_n_points,
        "joints": model.joints,
    }


def forward_kinematics(plan: dict,
                       q: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run FK for a batch of joint vectors.

    Parameters
    ----------
    plan : dict
        Output of :func:`build_fk_plan`.
    q : torch.Tensor
        Shape ``(B, J)`` joint vector; column indices correspond to
        ``joint_name_to_idx``.

    Returns
    -------
    transforms : dict[link_name -> (B, 4, 4)] in root-link frame.
    """
    if q.ndim != 2:
        raise ValueError(f"q must be 2-D (B, J), got shape {tuple(q.shape)}")
    B = q.shape[0]
    device = plan["device"]

    eye = torch.eye(4, dtype=torch.float32, device=device).expand(B, 4, 4)
    transforms: dict[str, torch.Tensor] = {plan["root_link"]: eye.clone()}

    for i, j_spec in enumerate(plan["joints"]):
        parent = plan["parents"][i]
        child = plan["children"][i]
        T_origin = plan["Ts_origin"][i].unsqueeze(0).expand(B, 4, 4)

        if plan["is_actuated"][i]:
            idx = plan["joint_idx_for_q"][i]
            if idx >= 0:
                mult = plan["mimic_mult"][i]
                off = plan["mimic_offset"][i]
                theta_or_d = q[:, idx] * mult + off
            else:
                theta_or_d = torch.zeros(B, dtype=q.dtype, device=device)
            if plan["is_prismatic"][i]:
                # Translate by theta * axis.
                trans = plan["axes"][i].view(1, 3) * theta_or_d.view(-1, 1)
                T_joint = eye.clone()
                T_joint[:, :3, 3] = trans
            else:
                R = _axis_angle_rotation(plan["axes"][i], theta_or_d)
                T_joint = eye.clone()
                T_joint[:, :3, :3] = R
            T_local = T_origin @ T_joint
        else:
            T_local = T_origin

        if parent not in transforms:
            raise RuntimeError(
                f"FK reached joint with unprocessed parent {parent!r}; "
                "URDF joints not topologically sorted?"
            )
        transforms[child] = transforms[parent] @ T_local

    return transforms


def transform_points_to_root(plan: dict,
                             transforms: dict[str, torch.Tensor]) -> torch.Tensor:
    """Concatenate all link point clouds, expressed in the root-link frame.

    Returns
    -------
    points_root : (B, N_total, 3) torch tensor.
    """
    parts = []
    for name, pts_h in plan["link_points"].items():
        # pts_h: (P, 4) ; transforms[name]: (B, 4, 4)
        T = transforms[name]
        # Result: (B, P, 4) = (B, 1, 4, 4) ⊗ (1, P, 4) — use einsum
        out = torch.einsum("bij,pj->bpi", T, pts_h)[..., :3]
        parts.append(out)
    if not parts:
        raise RuntimeError("No link has sampled points; cannot run FK.")
    return torch.cat(parts, dim=1)
