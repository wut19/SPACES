"""
Pick a small set of informative frames for the extrinsic fitter.

We want frames where:

* The GT mask is *large* enough to give a useful silhouette (not tiny /
  highly occluded).
* The GT mask is reasonably *compact* (filtering out broken or noisy
  SAM3 outputs).
* The joint configurations are *diverse* (farthest-point sampling in
  joint space — improves silhouette discrimination).

The function returns the indices of the chosen frames in the original
sequence.
"""

from __future__ import annotations

import numpy as np


def _mask_metrics(mask: np.ndarray, min_area_frac: float) -> tuple[float, float]:
    """Return ``(compactness, area)``. ``compactness = area / bbox_area`` (a clean,
    filled silhouette scores high); ``compactness`` is 0 if the mask is below the
    minimum area fraction. ``area`` is always the raw pixel count."""
    H, W = mask.shape
    m = (mask > 0)
    area = float(m.sum())
    if area / (H * W) < min_area_frac:
        return 0.0, area
    ys, xs = np.where(m)
    bbox_area = float((ys.max() - ys.min() + 1) * (xs.max() - xs.min() + 1))
    return (area / bbox_area if bbox_area > 0 else 0.0), area


def select_informative_frames(masks: list[np.ndarray],
                              joints: np.ndarray,
                              n_select: int = 8,
                              min_area_frac: float = 0.01,
                              max_area_pct: float = 65.0,
                              ) -> list[int]:
    """Pick ``n_select`` frames good for silhouette extrinsic fitting.

    Prefers frames that are (a) not tiny (area >= ``min_area_frac`` of the image),
    (b) NOT among the largest masks, (c) compact, and (d) diverse in joint space.

    (b) is the key fix: big close-up masks are typically over-segmented /
    motion-blurred / time-misaligned and disagree strongly with the projected
    URDF, which drives the optimiser to a wrong pose. (The previous ``area^2``
    score actively *preferred* them.) We therefore drop masks above the
    ``max_area_pct`` percentile of the non-empty areas, relaxing the gate only if
    too few frames remain.

    Returns a sorted list of frame indices.
    """
    N = len(masks)
    if N == 0:
        return []
    H, W = masks[0].shape
    metrics = [_mask_metrics(m, min_area_frac) for m in masks]
    compact = np.array([c for c, _ in metrics])
    areas = np.array([a for _, a in metrics])
    nonempty = areas[areas > 0]
    if nonempty.size == 0:
        return sorted(np.argsort(-areas)[:n_select].tolist())

    min_area = min_area_frac * H * W

    def _valid(pct: float) -> np.ndarray:
        hi = float(np.percentile(nonempty, pct))
        return np.where((areas >= min_area) & (areas <= hi))[0]

    valid = _valid(max_area_pct)
    for pct in (80.0, 90.0, 100.0):          # relax the upper gate if too few pass
        if valid.size >= n_select:
            break
        valid = _valid(pct)
    if valid.size == 0:
        return sorted(np.argsort(-areas)[:n_select].tolist())
    if valid.size <= n_select:
        return sorted(valid.tolist())

    # Farthest-point sampling in joint space, seeded by the most compact frame and
    # weighted by compactness (clean silhouette). Area is NOT rewarded.
    q = joints[valid]
    s = np.clip(compact[valid], 1e-3, None)
    selected = [int(np.argmax(s))]
    dists = np.linalg.norm(q - q[selected[-1]], axis=1)
    while len(selected) < n_select:
        weighted = dists * (s / s.max())
        weighted[selected] = -np.inf
        nxt = int(np.argmax(weighted))
        selected.append(nxt)
        dists = np.minimum(dists, np.linalg.norm(q - q[nxt], axis=1))

    return sorted(valid[selected].tolist())
