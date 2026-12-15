"""
spaces.extrinsic
==============

Silhouette-based camera-extrinsic optimisation for the augmentation
pipeline. Decoupled from SAM3 / ProPainter / DrRobot; takes URDF +
per-frame joints + intrinsics + GT masks, produces a single 4×4
``T_cam_in_urdf_root``.

Public entry points
-------------------
* :func:`fit_extrinsic.fit_extrinsic`  — Python API.
* :mod:`fit_extrinsic.cli`             — command-line interface.
"""

from .camera import Intrinsics
from .fit import (
    RefineConfig,
    fit_extrinsic,
)
from .frame_selector import select_informative_frames
from .urdf_loader import URDFModel, parse_urdf, sample_link_points, summarize

__all__ = [
    "Intrinsics",
    "URDFModel",
    "parse_urdf",
    "sample_link_points",
    "summarize",
    "RefineConfig",
    "fit_extrinsic",
    "select_informative_frames",
]
