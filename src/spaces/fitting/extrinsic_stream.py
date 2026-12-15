"""Streaming, reuse-aware camera-extrinsic estimation for CEI-DROID datasets.

The camera rig is *usually* fixed across a dataset, so ONE well-estimated
extrinsic per camera projects the robot correctly onto every episode. But some
datasets move a third-person camera between episodes, so a single extrinsic no
longer fits — those episodes need their own.

This module **streams** the estimation across episodes. It maintains, per
camera, a *pool* of already-well-estimated extrinsics plus a mapping
``episode -> extrinsic`` on disk. For each ``(episode, camera)`` it measures the
**projection overlap** — the mean silhouette IoU between the URDF point-splat
projected through a pooled extrinsic and that episode's SAM3 masks — using the
*same* metric the fitter optimises (:func:`spaces.extrinsic.fit._point_iou_cost`).

Decision per episode+camera:

* If the best pooled extrinsic's overlap is ``>= max(min_iou, ratio * fit_iou)``
  (``fit_iou`` = the pooled extrinsic's own fitted overlap, i.e. "the estimated
  one"), that camera is already well-estimated for this episode → **copy**
  (reuse) it; no refit.
* Otherwise the camera is *unestimated* for this episode → **fit** a fresh
  extrinsic (via a caller-supplied ``fit_fn``) and, if it clears the floor, add
  it to the pool.

On-disk artifacts (under ``<dataset_root>/<camera>_ext_param/``):

* ``extrinsic.json``       — the primary (seed) extrinsic; the renderer's
                             default, kept for backward compatibility. It is
                             pool member id ``"shared"``.
* ``pool/<ep_key>.json``   — extra distinct extrinsics fitted for episodes the
                             shared one didn't fit.
* ``extrinsic_map.json``   — the mapping (see :func:`load_mapping`). Paths are
                             stored *relative to* ``dataset_root`` for portability
                             across machines / shared filesystems.

The mapping file is guarded by a POSIX file lock so overlapping episodes in the
streaming orchestrator can update it concurrently without clobbering each other.
"""

from __future__ import annotations

import contextlib
import glob
import json
import os
import sys
import tempfile
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import numpy as np


# ────────────────────────────────────────────────────────────────────
# Thresholds + eval config
# ────────────────────────────────────────────────────────────────────

@dataclass
class Thresholds:
    """Two-tier acceptance rule, relative to each pooled extrinsic's own fitted
    overlap ``fit_iou`` (with an absolute floor ``min_iou``):

        overlap >= max(min_iou, copy_ratio * fit_iou)  -> COPY  (reuse, no refit)
        overlap >= max(min_iou, gui_ratio  * fit_iou)  -> finetune the pooled pose (headless
            CMA-ES, warm-started from the best pooled pose — a cheap finetune)
        below that                                      -> WARM-START GUI refit
            (blocks for a human pick, then CMA-ES refine — the pose moved too far
             for a blind finetune to recover)
    """
    min_iou: float = 0.35
    copy_ratio: float = 0.9
    gui_ratio: float = 0.8


@dataclass
class EvalCfg:
    """Controls for the overlap measurement (mirrors the fitter's final IoU)."""
    n_select: int = 12          # informative frames scored (like the fitter)
    min_area_frac: float = 0.01
    n_points_per_link: int = 1000
    # "auto" -> cuda when available. The objective projects and splats tens of
    # thousands of points per frame; on CPU that is ~4x slower per call and was a
    # large part of the extrinsic stage's wall time.
    device: str = "auto"


# ────────────────────────────────────────────────────────────────────
# Overlap metric — the same silhouette IoU the fitter optimises
# ────────────────────────────────────────────────────────────────────

@lru_cache(maxsize=4)
def _urdf_model(urdf_path: str, n_points_per_link: int):
    from spaces.extrinsic.urdf_loader import parse_urdf, sample_link_points

    model = parse_urdf(urdf_path)
    sample_link_points(model, n_points_per_link=n_points_per_link, verbose=False)
    return model


def _load_extrinsic(ext_json: str | Path):
    """Return ``(T_cam_in_root (4,4) float32, Intrinsics, blob)``."""
    from spaces.extrinsic.camera import Intrinsics

    blob = json.loads(Path(ext_json).read_text())
    T = np.asarray(blob["T_cam_in_urdf_root"], dtype=np.float32)
    I = blob["intrinsics"]
    intr = Intrinsics(float(I["fx"]), float(I["fy"]), float(I["cx"]), float(I["cy"]),
                      int(I["width"]), int(I["height"]))
    return T, intr, blob


def extrinsic_fit_iou(ext_json: str | Path) -> Optional[float]:
    """The extrinsic's own fitted overlap (``fit_stats.iou_final``), or None."""
    try:
        blob = json.loads(Path(ext_json).read_text())
        return float(blob.get("fit_stats", {}).get("iou_final"))
    except Exception:
        return None


def _load_masks(masks_dir: str | Path) -> list[np.ndarray]:
    """Read a mask dir, memoised per (dir, file count, newest mtime).

    ``compute_episode_iou`` is called more than once per episode — for this
    episode's overlap and again to re-measure a pooled pose's reference — and each
    call re-read every PNG. That is a few hundred milliseconds on a local disk but
    seconds to minutes on a network mount, which is where the whole extrinsic
    stage's wall time was going. Keyed on the directory's file count and newest
    mtime so a dir still being written is never served stale.
    """
    d = Path(masks_dir)
    files = sorted(glob.glob(str(d / "*.png")))
    if not files:
        return []
    # Cheap validity stamp. stat()-ing every file costs one round-trip each on a
    # network mount -- the same cost this cache exists to avoid -- so key on the
    # count plus the newest of a small sample. A mask dir is written once by SAM3
    # and then read; partial writes change the count, which is caught.
    probe = files if len(files) <= 8 else (files[:4] + files[-4:])
    try:
        key = (str(d), len(files), max(Path(f).stat().st_mtime_ns for f in probe))
    except OSError:
        key = (str(d), len(files), 0)
    hit = _MASK_CACHE.get(key)
    if hit is not None:
        _MASK_CACHE.move_to_end(key)          # LRU
        return hit
    from spaces.extrinsic.mask_io import read_masks

    out = read_masks(files)
    # Several dirs are in play per episode: this episode's masks, plus the SOURCE
    # episode of each pool member whose reference has to be re-measured. A
    # single-entry cache thrashed on exactly that alternation -- every pool member
    # re-read ~316 files -- which on a network mount turned an O(pool) scan into
    # O(pool) x 15 s. Keep a few dirs so alternating access hits.
    _MASK_CACHE[key] = out
    while len(_MASK_CACHE) > _MASK_CACHE_MAX:
        _MASK_CACHE.popitem(last=False)       # evict least-recently-used
    return out


def compute_episode_iou(
    episode_json: str | Path,
    camera: str,
    ext_json: str | Path,
    masks_dir: str | Path,
    *,
    cfg: EvalCfg = EvalCfg(),
    urdf: str | None = None,
    joint_source: str | None = None,
) -> dict:
    """Mean silhouette IoU of ``ext_json`` projected onto this episode's masks.

    Reuses the fitter's exact per-frame cost
    (:func:`spaces.extrinsic.fit._point_iou_cost`) so the number is directly
    comparable to the ``iou_final`` stored when the extrinsic was fitted.

    Returns ``{"iou": float, "n_frames": int, "selected": [...]}``. ``iou`` is
    0.0 when no usable frames/masks are available.
    """
    import torch

    from spaces.extrinsic import se3
    from spaces.extrinsic.fit import _point_iou_cost
    from spaces.extrinsic.frame_selector import select_informative_frames
    from spaces.extrinsic.kinematics import (
        build_fk_plan, forward_kinematics, transform_points_to_root,
    )
    from spaces.extrinsic.cei_adapter import (
        default_joint_names_for, default_joint_source_for_camera,
        default_urdf_for_camera, extract_joints, load_cei_episode,
    )

    urdf = urdf or default_urdf_for_camera(camera)
    if urdf is None:
        raise ValueError(f"No default URDF for camera {camera!r}; pass urdf=.")
    joint_source = joint_source or default_joint_source_for_camera(camera)

    T, intr, _ = _load_extrinsic(ext_json)
    data = load_cei_episode(episode_json)
    joints, inferred, _ = extract_joints(data, source=joint_source)
    names = default_joint_names_for(camera, joint_source) or inferred

    masks = _load_masks(masks_dir)
    if not masks:
        return {"iou": 0.0, "n_frames": 0, "selected": []}
    n = min(len(masks), joints.shape[0])
    masks, joints = masks[:n], joints[:n]

    Hm, Wm = masks[0].shape
    if (Wm, Hm) != (intr.width, intr.height):
        intr = intr.scaled(Wm, Hm)

    selected = select_informative_frames(
        masks, joints, n_select=cfg.n_select, min_area_frac=cfg.min_area_frac)
    if not selected:
        return {"iou": 0.0, "n_frames": 0, "selected": []}

    # "auto" -> the GPU when there is one; the projection/splat objective is the
    # expensive part and it is ~4x faster there.
    _dev = cfg.device
    if str(_dev) == "auto":
        _dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = _urdf_model(str(urdf), cfg.n_points_per_link)
    plan = build_fk_plan(model, {n_: i for i, n_ in enumerate(names)}, device=_dev)
    q = torch.tensor(joints[selected], dtype=torch.float32, device=_dev)
    with torch.no_grad():
        tfs = forward_kinematics(plan, q)
        pts = transform_points_to_root(plan, tfs).detach().cpu().numpy()
    sel_masks = [masks[i] for i in selected]

    cost = _point_iou_cost(se3.np_matrix_to_xi(T.astype(np.float32)), pts, sel_masks, intr)
    return {"iou": float(1.0 - cost), "n_frames": len(selected), "selected": list(selected)}


# ────────────────────────────────────────────────────────────────────
# On-disk pool + mapping
# ────────────────────────────────────────────────────────────────────

SHARED_ID = "shared"

# (dir, n_files, newest mtime) -> masks. See _load_masks. An OrderedDict used as a
# small LRU: an episode's decision alternates between its own mask dir and the
# source-episode dir of each pool member whose reference is re-measured, so a
# single slot thrashes and re-reads hundreds of PNGs per pool member.
_MASK_CACHE: "OrderedDict[tuple, list]" = OrderedDict()
_MASK_CACHE_MAX = 6


def ext_param_dir(dataset_root: str | Path, camera: str) -> Path:
    return Path(dataset_root) / f"{camera}_ext_param"


def shared_extrinsic_path(dataset_root: str | Path, camera: str) -> Path:
    return ext_param_dir(dataset_root, camera) / "extrinsic.json"


def mapping_path(dataset_root: str | Path, camera: str) -> Path:
    return ext_param_dir(dataset_root, camera) / "extrinsic_map.json"


def pool_member_path(dataset_root: str | Path, camera: str, ep_key: str) -> Path:
    return ext_param_dir(dataset_root, camera) / "pool" / f"{ep_key}.json"


def episode_key(episode_json: str | Path) -> str:
    """Stable, human-readable episode identity: the inner episode stem."""
    return Path(episode_json).stem


def _rel(dataset_root: Path, p: Path) -> str:
    """Store paths relative to dataset_root (portable across mounts)."""
    p = Path(p).resolve()
    dataset_root = Path(dataset_root).resolve()
    try:
        return str(p.relative_to(dataset_root))
    except ValueError:
        return str(p)


def _abs(dataset_root: Path, rel: str) -> Path:
    p = Path(rel)
    return p if p.is_absolute() else (Path(dataset_root) / p)


@contextlib.contextmanager
def _locked(path: Path):
    """POSIX flock around a per-mapping ``.lock`` file (blocking)."""
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    lock_file = path.with_suffix(path.suffix + ".lock")
    fd = open(lock_file, "w")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        fd.close()


def load_mapping(dataset_root: str | Path, camera: str,
                 thresholds: Thresholds = Thresholds()) -> dict:
    """Load (or initialise) the per-camera mapping dict.

    The pool is seeded from ``extrinsic.json`` (id ``"shared"``) if present and
    not already recorded, so a mapping created after a plain single fit still
    knows about the shared extrinsic.
    """
    dataset_root = Path(dataset_root)
    mp_path = mapping_path(dataset_root, camera)
    if mp_path.is_file():
        try:
            mp = json.loads(mp_path.read_text())
        except Exception:
            mp = {}
    else:
        mp = {}
    mp.setdefault("camera", camera)
    mp.setdefault("version", 1)
    mp.setdefault("thresholds", {"min_iou": thresholds.min_iou,
                                 "copy_ratio": thresholds.copy_ratio,
                                 "gui_ratio": thresholds.gui_ratio})
    mp.setdefault("pool", [])
    mp.setdefault("episodes", {})

    shared = shared_extrinsic_path(dataset_root, camera)
    have_shared = any(m.get("id") == SHARED_ID for m in mp["pool"])
    if shared.is_file() and not have_shared:
        mp["pool"].insert(0, {
            "id": SHARED_ID,
            "path": _rel(dataset_root, shared),
            "source_episode": None,
            "fit_iou": extrinsic_fit_iou(shared),
        })
    return mp


def save_mapping(dataset_root: str | Path, camera: str, mp: dict) -> Path:
    """Atomically write the mapping JSON.

    mkstemp creates the temp file 0600 and os.replace preserves that, which left
    the mapping unreadable to anyone but its writer — on the documented
    shared-filesystem multi-node run (or from a container with a different uid)
    the renderer then silently fell back to the shared extrinsic. Match the
    sibling artifacts (respect the umask, as a normal open() would).
    """
    mp_path = mapping_path(dataset_root, camera)
    mp_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(mp_path.parent), suffix=".tmp")
    with os.fdopen(fd, "w") as f:
        json.dump(mp, f, indent=2)
        f.write("\n")
    umask = os.umask(0o022)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)
    os.replace(tmp, mp_path)
    return mp_path


def resolve_episode_extrinsic(dataset_root: str | Path, camera: str,
                              episode_json: str | Path) -> Path:
    """Return the extrinsic assigned to this episode by the mapping.

    Falls back to the shared ``extrinsic.json`` when the mapping is absent or
    has no entry for the episode (i.e. the classic single-extrinsic behaviour).
    Used by the renderer.
    """
    dataset_root = Path(dataset_root)
    mp_path = mapping_path(dataset_root, camera)
    if mp_path.is_file():
        # A mapping that exists but cannot be read is NOT the classic case: it
        # means this episode may have its own pose and we are about to render it
        # with someone else's. Say so — silently misprojecting is worse.
        try:
            mp = json.loads(mp_path.read_text())
        except Exception as exc:
            print(f"[ext-stream] WARNING: cannot read {mp_path} ({type(exc).__name__}: "
                  f"{exc}); falling back to the shared extrinsic — if this camera "
                  f"moved during the dataset, this episode will misproject",
                  file=sys.stderr)
            return shared_extrinsic_path(dataset_root, camera)
        entry = mp.get("episodes", {}).get(episode_key(episode_json))
        if entry and entry.get("extrinsic"):
            cand = _abs(dataset_root, entry["extrinsic"])
            if cand.is_file():
                return cand
            print(f"[ext-stream] WARNING: {mp_path.name} assigns "
                  f"{entry['extrinsic']} to {episode_key(episode_json)} but that "
                  f"file is missing; falling back to the shared extrinsic",
                  file=sys.stderr)
    return shared_extrinsic_path(dataset_root, camera)


# ────────────────────────────────────────────────────────────────────
# Streaming ensure — copy a well-estimated extrinsic or fit a fresh one
# ────────────────────────────────────────────────────────────────────

def thresholds_dict(th: "Thresholds") -> dict:
    """The gate settings that decide an assignment, recorded with each entry."""
    return {"min_iou": float(th.min_iou), "copy_ratio": float(th.copy_ratio),
            "gui_ratio": float(th.gui_ratio)}


def episode_assigned(dataset_root: str | Path, camera: str,
                     episode_json: str | Path,
                     thresholds: "Thresholds" = None) -> bool:
    """Does this ``(episode, camera)`` already have a usable extrinsic assigned?

    Lets a resume skip the ensure step entirely instead of starting a subprocess
    that only reads the mapping and reports ``cached``. The gate settings are
    recorded with each entry, so changing ``--extrinsic_min_iou`` / ``iou_ratio``
    / ``gui_ratio`` expires the record and the episode is decided again rather
    than silently keeping a decision made under different rules.
    """
    dataset_root = Path(dataset_root)
    mp_path = mapping_path(dataset_root, camera)
    if not mp_path.is_file():
        return False
    try:
        mp = json.loads(mp_path.read_text())
    except Exception:
        return False
    rec = (mp.get("episodes") or {}).get(episode_key(episode_json))
    if not isinstance(rec, dict) or rec.get("status") not in ("copied", "fitted"):
        return False
    if not _abs(dataset_root, str(rec.get("extrinsic") or "")).is_file():
        return False
    if thresholds is not None:
        # Entries written before the per-entry stamp fall back to the mapping's own
        # `thresholds`, which records the gate in force when it was created — that
        # is the real value, not a guess.
        used = rec.get("thresholds") or mp.get("thresholds")
        want = thresholds_dict(thresholds)
        if not isinstance(used, dict):
            return False
        if any(abs(float(used.get(k, float("nan"))) - v) > 1e-9 for k, v in want.items()):
            return False
    return True


def eval_params(cfg: "EvalCfg") -> dict:
    """The knobs that change what :func:`compute_episode_iou` returns.

    Stored beside a pool member's ``eval_iou`` so a reference measured with
    different settings is never compared against a fresh measurement.
    """
    return {"n_select": int(cfg.n_select),
            "n_points_per_link": int(cfg.n_points_per_link),
            "min_area_frac": float(cfg.min_area_frac)}


def register_pool_member(dataset_root: str | Path, camera: str, *, member_id: str,
                         path: Path, source_episode: Optional[str],
                         fit_iou: Optional[float], eval_iou: Optional[float] = None,
                         params: Optional[dict] = None,
                         thresholds: "Thresholds" = None) -> None:
    """Insert or update one pool member (locked, merge-safe)."""
    dataset_root = Path(dataset_root)
    th = thresholds or Thresholds()
    with _locked(mapping_path(dataset_root, camera)):
        mp = load_mapping(dataset_root, camera, th)
        rel = _rel(dataset_root, path)
        for m in mp["pool"]:
            if m.get("id") == member_id:
                m.update({k: v for k, v in
                          {"path": rel, "source_episode": source_episode,
                           "fit_iou": fit_iou, "eval_iou": eval_iou,
                           "eval_params": params}.items() if v is not None})
                break
        else:
            mp["pool"].append({"id": member_id, "path": rel,
                               "source_episode": source_episode, "fit_iou": fit_iou,
                               "eval_iou": eval_iou, "eval_params": params})
        save_mapping(dataset_root, camera, mp)


def _member_reference(member: dict, params: dict, dataset_root: Path, camera: str,
                      eval_cfg: "EvalCfg",
                      masks_for: Optional["MasksFor"], verbose: bool) -> tuple[Optional[float], bool]:
    """The overlap this pooled pose is *known* to reach, in the current units.

    The gate is a ratio of the episode's measured overlap to this reference, so
    the two numbers have to come from the same measurement. Preference order:

    1. ``eval_iou`` recorded with matching ``eval_params`` — measured by
       :func:`compute_episode_iou` on the episode the pose was fitted from, so it
       is directly comparable.
    2. a fresh measurement on that source episode, when the recorded params no
       longer match (someone changed ``n_points_per_link`` / ``eval_n_select``).
    3. the fitter's own ``fit_iou``. This is NOT the same measurement — the
       fitter scores its own selected frames at its own resolution and is
       optimistically biased — so it is only a fallback for a pose whose source
       episode is unknown (a pre-existing extrinsic.json). Being an upper bound
       it errs towards re-fitting, never towards reusing a wrong pose.

    Returns (reference, refreshed) where ``refreshed`` means the member dict was
    updated in place and should be persisted.
    """
    stored = member.get("eval_iou")
    if stored is not None and member.get("eval_params") == params:
        return float(stored), False

    src_ep = member.get("source_episode")
    if src_ep and masks_for is not None:
        found = masks_for(src_ep)
        if found is not None:
            src_json, src_masks = found
            try:
                r = compute_episode_iou(src_json, camera,
                                        _abs(dataset_root, member["path"]), src_masks,
                                        cfg=eval_cfg)
            except Exception as exc:
                if verbose:
                    print(f"[ext-stream] pool '{member.get('id')}': could not "
                          f"re-measure its reference on {src_ep} ({exc}); using fit_iou")
            else:
                member["eval_iou"] = round(float(r["iou"]), 5)
                member["eval_params"] = params
                if verbose:
                    print(f"[ext-stream] pool '{member.get('id')}': reference "
                          f"re-measured on its own episode {src_ep} -> "
                          f"{member['eval_iou']:.4f} (eval settings changed)")
                return float(member["eval_iou"]), True

    fit_iou = member.get("fit_iou")
    return (float(fit_iou) if fit_iou else None), False


# fit_fn(episode_json, camera, out_path, mode, init_ext) -> fitted mean IoU.
#   * mode: "finetune_pooled" (CMA-ES from init_ext) or "warmstart_gui" (ask the operator)
#     (block on the browser picker, then CMA-ES refine from the human pose).
#   * init_ext: the best pooled extrinsic to warm-start an "auto" finetune from
#     (None when there is nothing to warm-start from; then the GUI is used).
# It must WRITE a fit_extrinsic-style extrinsic.json (T_cam_in_urdf_root +
# intrinsics + fit_stats.iou_final) to ``out_path``.
FitFn = Callable[[str, str, Path, str, Optional[Path]], float]

# masks_for(episode_key) -> (episode_json, masks_dir) for ANOTHER episode of this
# dataset, or None when it cannot be located. Supplied by the caller (it owns
# --mask_root); lets a pool member's reference be re-measured on the episode it
# was fitted from when the eval settings change.
MasksFor = Callable[[str], Optional[tuple[Path, Path]]]


def ensure_episode_extrinsic(
    dataset_root: str | Path,
    camera: str,
    episode_json: str | Path,
    masks_dir: str | Path,
    *,
    thresholds: Thresholds = Thresholds(),
    eval_cfg: EvalCfg = EvalCfg(),
    fit_fn: Optional[FitFn] = None,
    masks_for: Optional[MasksFor] = None,
    refit: bool = True,
    refit_mode: str = "warmstart_gui",   # kept for API compatibility; unused
    skip_existing: bool = True,
    reuse: bool = True,
    verbose: bool = True,
) -> dict:
    """Assign an extrinsic to ``(episode, camera)``, reusing the pool if possible.

    Two-tier decision on the best pooled extrinsic's projection overlap (see
    :class:`Thresholds`): ``>= copy_ratio*ref`` reuses it; between ``gui_ratio``
    and ``copy_ratio`` means the camera only drifted, so the pooled pose is a
    valid warm start and is **finetuned** with CMA-ES; below ``gui_ratio`` the
    pose moved too far to trust, so the **browser picker** is opened and the
    operator supplies the warm start. There is no cold-start mode.

    ``ref`` is what that pose is known to score *under this same measurement*
    (:func:`_member_reference`) — not the fitter's own IoU, which is measured
    differently and would make the ratio meaningless.

    The mapping lock is held only to read and to merge, never across the fit: a
    warm-start pick blocks on a human, and holding an exclusive lock through that
    would stall every other process touching this camera.

    ``reuse=False`` skips the pool entirely and estimates every episode's own
    pose. Scoring the pool is O(pool) at ~0.2 s per member and every fresh fit adds
    one, so on a dataset with many camera placements the phase becomes quadratic.
    Reuse was worth that when a fresh estimate meant blocking on a human pick; with
    ``--warm_start droid`` it costs ~10 s unattended, so scanning a large pool to
    maybe skip it is a net loss -- and a per-episode pose is the more correct answer
    when the rig may have moved between recordings.

    Returns the mapping entry:
    ``{"extrinsic": <abs path str>, "iou": float, "status": ..., "matched_pool_id": id|None}``
    where ``status`` is one of ``"copied"`` (reused a pooled extrinsic),
    ``"fitted"`` (a fresh one was fit + added to the pool; carries
    ``"warm_start"``), ``"low_iou_kept"`` (nothing cleared the floor and no fit
    was possible) or ``"cached"`` (already assigned on a previous run).
    """
    dataset_root = Path(dataset_root)
    ep_key = episode_key(episode_json)
    params = eval_params(eval_cfg)
    mp_path = mapping_path(dataset_root, camera)

    # ── phase 1 (locked): read the mapping and honour the cache ──────────
    with _locked(mp_path):
        mp = load_mapping(dataset_root, camera, thresholds)
        prev = mp["episodes"].get(ep_key)
        if (skip_existing and prev and prev.get("status") in ("copied", "fitted")
                and _abs(dataset_root, prev.get("extrinsic", "")).is_file()):
            if verbose:
                print(f"[ext-stream] {ep_key}[{camera}] cached -> {prev['extrinsic']} "
                      f"(iou={prev.get('iou')}, {prev.get('status')})")
            return {**prev, "extrinsic": str(_abs(dataset_root, prev["extrinsic"])),
                    "status": "cached"}
        pool = [dict(m) for m in mp["pool"]]          # snapshot; work unlocked

    # ── phase 2 (UNLOCKED): score the pool, then maybe fit ──────────────
    # Nothing here mutates the mapping, and the fit can block on the operator
    # for as long as they need without holding anyone else up.
    best, refreshed = None, {}
    if not reuse:
        # Reuse OFF: never score the pool, always estimate this episode's own pose.
        #
        # Scoring is O(pool) at ~0.2 s per member and a fresh fit ADDS a member, so
        # with many camera placements the phase becomes quadratic -- a 100-member
        # pool costs ~19 s per episode before anything is decided. Reuse existed to
        # avoid a fresh estimate when that meant blocking on a human pick. With
        # --warm_start droid an estimate is unattended and takes ~10 s, so paying
        # the pool scan to maybe avoid it is a net loss, and a per-episode pose is
        # the more correct answer anyway when the rig may have moved.
        if verbose:
            print(f"[ext-stream] {ep_key}[{camera}] reuse DISABLED -> estimating this "
                  f"episode's own extrinsic (pool of {len(pool)} not scored)")
    else:
        for member in pool:
            mpath = _abs(dataset_root, member["path"])
            if not mpath.is_file():
                continue
            r = compute_episode_iou(episode_json, camera, mpath, masks_dir, cfg=eval_cfg)
            ref, did_refresh = _member_reference(member, params, dataset_root, camera,
                                                eval_cfg, masks_for, verbose)
            if did_refresh:
                refreshed[member["id"]] = {"eval_iou": member["eval_iou"],
                                           "eval_params": member["eval_params"]}
            cand = {"pool_id": member["id"], "path": mpath, "iou": r["iou"], "ref": ref}
            if best is None or cand["iou"] > best["iou"]:
                best = cand
            if verbose:
                shown = f"{ref:.4f}" if ref else "unknown"
                print(f"[ext-stream] {ep_key}[{camera}] pool '{member['id']}' "
                      f"iou={r['iou']:.4f}  reference={shown}")

    ref = best["ref"] if best else None
    if ref:
        copy_thr = max(thresholds.min_iou, thresholds.copy_ratio * float(ref))
        gui_thr = max(thresholds.min_iou, thresholds.gui_ratio * float(ref))
    else:
        copy_thr = gui_thr = thresholds.min_iou

    new_member = None
    if best is not None and best["iou"] >= copy_thr:
        entry = {"extrinsic": _rel(dataset_root, best["path"]), "iou": round(best["iou"], 5),
                 "status": "copied", "matched_pool_id": best["pool_id"],
                 "thresholds": thresholds_dict(thresholds)}
        # This episode agrees with the pose better than anything recorded so far,
        # which is direct evidence of what the pose can reach: raise the bar.
        if best["iou"] > float(best["ref"] or 0):
            refreshed[best["pool_id"]] = {"eval_iou": round(best["iou"], 5),
                                          "eval_params": params}
        if verbose:
            print(f"[ext-stream] {ep_key}[{camera}] COPY pool '{best['pool_id']}' "
                  f"(iou={best['iou']:.4f} >= copy_thr {copy_thr:.4f})")
    elif refit and fit_fn is not None:
        # One estimation mode, two ways to obtain its warm start:
        #   near-miss -> the pooled pose IS a valid warm start, finetune it;
        #   far        -> ask the operator to pick a pose in the browser.
        mode = ("finetune_pooled"
                if (best is not None and best["iou"] >= gui_thr)
                else "warmstart_gui")
        out_path = pool_member_path(dataset_root, camera, ep_key)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        init_ext = best["path"] if best else None
        if verbose:
            shown = f"{best['iou']:.4f}" if best else "n/a"
            print(f"[ext-stream] {ep_key}[{camera}] UNESTIMATED (best pool iou={shown}, "
                  f"copy_thr={copy_thr:.4f}, finetune_thr={gui_thr:.4f}) -> {mode}")
        fit_iou_new = float(fit_fn(str(episode_json), camera, out_path, mode, init_ext))
        # Measure the fresh pose with the SAME metric the gate uses, so the next
        # episode compares like with like instead of against the fitter's number.
        try:
            self_iou = round(float(compute_episode_iou(
                episode_json, camera, out_path, masks_dir, cfg=eval_cfg)["iou"]), 5)
        except Exception as exc:
            self_iou = None
            if verbose:
                print(f"[ext-stream] {ep_key}[{camera}] could not self-measure the "
                      f"new pose ({exc}); its reference falls back to fit_iou")
        entry = {"extrinsic": _rel(dataset_root, out_path), "iou": self_iou if self_iou
                 is not None else round(fit_iou_new, 5),
                 "status": "fitted", "warm_start": mode, "matched_pool_id": ep_key,
                 "thresholds": thresholds_dict(thresholds)}
        new_member = {"id": ep_key, "path": _rel(dataset_root, out_path),
                      "source_episode": ep_key, "fit_iou": fit_iou_new,
                      "eval_iou": self_iou, "eval_params": params if self_iou else None}
        if verbose:
            shown = f"{self_iou:.4f}" if self_iou is not None else "n/a"
            print(f"[ext-stream] {ep_key}[{camera}] FIT done via {mode} "
                  f"(fit_iou={fit_iou_new:.4f}, measured={shown}) -> "
                  f"pool member '{ep_key}'")
    else:
        fallback = best["path"] if best else shared_extrinsic_path(dataset_root, camera)
        entry = {"extrinsic": _rel(dataset_root, fallback),
                 "iou": round(best["iou"], 5) if best else 0.0,
                 "status": "low_iou_kept",
                 "matched_pool_id": best["pool_id"] if best else None}
        if verbose:
            print(f"[ext-stream] {ep_key}[{camera}] LOW-IoU and no refit; "
                  f"keeping '{entry['matched_pool_id']}' (iou={entry['iou']})")

    # ── phase 3 (locked): merge into whatever the mapping says NOW ───────
    # Another process may have added a pool member or assigned other episodes
    # while we were fitting, so re-read rather than writing back the snapshot.
    with _locked(mp_path):
        mp = load_mapping(dataset_root, camera, thresholds)
        for member in mp["pool"]:
            upd = refreshed.get(member.get("id"))
            if upd:
                member.update(upd)
        if new_member is not None:
            for i, member in enumerate(mp["pool"]):
                if member.get("id") == new_member["id"]:
                    mp["pool"][i] = new_member
                    break
            else:
                mp["pool"].append(new_member)
        mp["episodes"][ep_key] = entry
        save_mapping(dataset_root, camera, mp)

    return {**entry, "extrinsic": str(_abs(dataset_root, entry["extrinsic"]))}
