"""
spaces.cei
========

Cross-Embodiment Interface: align a *source* embodiment's pose/action sequence
to a *target* embodiment by matching functional (contact-point) representations
via CEM + SGD over differentiable MJCF kinematics.

Ported from DiffuCE (``diffuce/cei``) and adapted to this repo's MJCF assets
(``assets/<robot>``) and CEI-DROID action format. See
``spaces.cei.embodiments`` for the source/target registry and convenience
``build_cei`` / ``align`` helpers.

Heavy deps (``pytorch_kinematics`` / ``torchsdf`` / optional ``pytorch3d``) are
imported lazily; building a robot model also needs per-link contact-point JSONs
under ``configs/cei/``.
"""

from .cross_embodiment_interface import SequentialCEI, SliceCEI
from .similarities import chamfer_distance, directional_chamfer_distance

__all__ = [
    "SliceCEI",
    "SequentialCEI",
    "chamfer_distance",
    "directional_chamfer_distance",
]
