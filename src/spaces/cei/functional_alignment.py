"""
Align a **source** embodiment's action sequence to a **target** embodiment by
matching their functional (contact-point) representations.

Adapted from DiffuCE (scripts/functional_alignment.py): the robosuite
``RobosuiteEnv`` and robomimic ``demo_*`` HDF5 sources are replaced by this
repo's ``spaces.cei.embodiments`` registry and CEI-DROID episode actions
(``spaces.dataset.droid2cei`` output). Saves the aligned target ``robot_ctrl`` to
an ``.npy``.

Source actions must match the **source embodiment's** DoF count (the alignment
runs in the source end-effector model's joint space). A CEI ``qpos`` sequence
([7 arm joints, gripper]) does *not* match an EE-only model's DoFs — supply an
explicit ``--org_path`` .npy of source robot_ctrl, or a ``--field`` whose width
matches, otherwise a clear error is raised.

Run:
    python -m spaces.cei.functional_alignment \
        --source robotiq_2f85 --target linkerhand_l10_right \
        --org_path source_ctrls.npy --output aligned.npy --epochs 300
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from spaces.config import apply_config

from .cross_embodiment_interface import SequentialCEI, SliceCEI
from .embodiments import EMBODIMENTS, embodiment_params, load_cei_episode_actions
from .similarities import directional_chamfer_distance


def func_align(source: str, target: str, org_ctrls, *, sequential: bool = True,
               weight: float = 0.5, epochs: int = 300, n_surface_points: int = 2000,
               device: str = "cuda", is_visual: bool = False, verbose: bool = True):
    """Build a (Sequential|Slice)CEI and align ``org_ctrls`` to ``target``.

    ``org_ctrls`` : (L, N) / (B, L, N) for sequential, or (N,) / (B, N) for slice,
    where N == source embodiment n_dofs. Returns the aligned target robot_ctrl
    (numpy)."""
    similarity = lambda x, y: directional_chamfer_distance(x, y, dir_wts=weight)
    org_params = embodiment_params(source, n_surface_points=n_surface_points, is_visual=is_visual)
    tar_params = embodiment_params(target, n_surface_points=n_surface_points, is_visual=is_visual)
    cls = SequentialCEI if sequential else SliceCEI
    cei = cls(org_params, tar_params, similarity, device=device)

    org = torch.as_tensor(np.asarray(org_ctrls), dtype=torch.float32, device=device)
    if org.shape[-1] != cei.org_robot.n_dofs:
        raise SystemExit(
            f"source action dim {org.shape[-1]} != source '{source}' n_dofs "
            f"{cei.org_robot.n_dofs}. Provide robot_ctrl matching the source "
            f"end-effector model's joints (e.g. via --org_path)."
        )
    init_tar = 0.5 * (cei.tar_robot.joints_lower + cei.tar_robot.joints_upper)
    if sequential:
        tar = cei.functional_alignment(org, init_tar, epochs=epochs, verbose=verbose)
    else:
        tar = cei.functional_alignment(org, init_tar, verbose=verbose)
    return tar.squeeze().detach().cpu().numpy()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Cross-embodiment action alignment (source->target).")
    p.add_argument("--source", default="robotiq_2f85", choices=sorted(EMBODIMENTS))
    p.add_argument("--target", default="linkerhand_l10_right", choices=sorted(EMBODIMENTS))
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--org_path", help=".npy of source robot_ctrl (..., src_n_dofs).")
    src.add_argument("--episode_json", help="CEI-DROID episode JSON; source actions via --field.")
    p.add_argument("--field", default="qpos", help="CEI episode field for source actions (qpos/gripper_position/joint_positions).")
    p.add_argument("--slice", dest="sequential", action="store_false", help="Single-slice align (default: sequential).")
    p.add_argument("--weight", type=float, default=0.5, help="Directional-chamfer direction weight.")
    p.add_argument("--epochs", type=int, default=300)
    p.add_argument("--n_surface_points", type=int, default=2000)
    p.add_argument("--is_visual", action="store_true")
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True, help="Output .npy for the aligned target actions.")
    apply_config(p, "cei.functional_alignment")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.org_path:
        org_ctrls = np.load(args.org_path)
    else:
        org_ctrls = load_cei_episode_actions(args.episode_json, field=args.field)
    tar = func_align(
        args.source, args.target, org_ctrls,
        sequential=args.sequential, weight=args.weight, epochs=args.epochs,
        n_surface_points=args.n_surface_points, device=args.device, is_visual=args.is_visual,
    )
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, tar)
    print(f"[func_align] {args.source} -> {args.target}: wrote aligned actions {tuple(tar.shape)} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
