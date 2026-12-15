"""
Canonical **episode-first** on-disk layout for SPACES stage artifacts.

This is the single source of truth for *where every stage writes its output*,
shared by both the streaming orchestrator (``spaces.pipeline.stream``) and the
standalone per-stage CLIs (``obtain_mask`` / ``inpainting`` / ``fit_cei`` /
``align_dataset`` / ``render_cei_episode`` / ``trajectory_visualizer``), so the
two paths produce an identical tree and are freely interchangeable.

Given a per-episode relative path ``ep_rel = <outer>/<inner>`` (the same
``<outer>/<inner>`` a CEI episode has under ``data/droid_cei/``) and a root
(``DEFAULT_INTERMEDIATE_ROOT`` by default), the layout is::

    <root>/<outer>/<inner>/
        aligned/<target>/<inner>.json         # aligned target-embodiment episode JSON
        aligned/<target>/<inner>.qpos.npy     # aligned per-frame qpos
        masks/<cam>/masks/*.png               # SAM3 masks
        inpainted/<cam>/<stem>/inpaint_out.mp4# ProPainter robot-free background
        extrinsic/<cam>/extrinsic.json        # this episode's fitted camera pose
        extrinsic/<cam>/extrinsic.overlay.mp4 #   + its debug overlay
        renders/<target>_<cam>/               # RoboGS frames + robot mp4 + composite

``<stem>`` is the source video stem (``wrist1`` for the wrist camera, otherwise
the camera name), matching ProPainter's per-video output subdir.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

_PathLike = Union[str, Path]

# Default shared root for every stage's artifacts (the orchestrator's
# --intermediate_root). Standalone tools default here too.
DEFAULT_INTERMEDIATE_ROOT = "data/droid_cei_intermediate"


def video_stem(camera: str) -> str:
    """Source-video stem for a camera (``wrist`` -> ``wrist1``; else the name)."""
    return "wrist1" if camera == "wrist" else camera


def episode_subtree(root: _PathLike, ep_rel: _PathLike) -> Path:
    """``<root>/<outer>/<inner>`` — the per-episode subtree under ``root``."""
    return Path(root) / ep_rel


def mask_dir(root: _PathLike, ep_rel: _PathLike, camera: str) -> Path:
    """SAM3 masks directory: ``<subtree>/masks/<cam>/masks``.

    (SAM3 writes ``<...>/masks/*.png`` under the parent, so tools that pass an
    ``--output_dir`` to the segmenter use ``mask_dir(...).parent``.)"""
    return episode_subtree(root, ep_rel) / "masks" / camera / "masks"


def inpaint_dir(root: _PathLike, ep_rel: _PathLike, camera: str) -> Path:
    """ProPainter per-camera output dir: ``<subtree>/inpainted/<cam>``.

    ProPainter appends ``<video_stem>/inpaint_out.mp4`` under it."""
    return episode_subtree(root, ep_rel) / "inpainted" / camera


def inpaint_mp4(root: _PathLike, ep_rel: _PathLike, camera: str) -> Path:
    """The inpainted background mp4: ``<subtree>/inpainted/<cam>/<stem>/inpaint_out.mp4``."""
    return inpaint_dir(root, ep_rel, camera) / video_stem(camera) / "inpaint_out.mp4"


def aligned_dir(root: _PathLike, ep_rel: _PathLike, target: str) -> Path:
    """Aligned-trajectory dir for one target: ``<subtree>/aligned/<target>``.

    Keyed by **target embodiment** because that is what the retargeting produces:
    masks and the inpainted background are properties of the recording and are
    reused across targets, but the qpos trajectory is a property of the target
    robot. Sharing one path between targets would silently drive one robot with
    another's joint angles.
    """
    return episode_subtree(root, ep_rel) / "aligned" / target


def aligned_json(root: _PathLike, ep_rel: _PathLike, inner: str,
                 target: str) -> Path:
    """Aligned episode JSON: ``<subtree>/aligned/<target>/<inner>.json``."""
    return aligned_dir(root, ep_rel, target) / f"{inner}.json"


def aligned_qpos(root: _PathLike, ep_rel: _PathLike, inner: str,
                 target: str) -> Path:
    """Aligned per-frame qpos: ``<subtree>/aligned/<target>/<inner>.qpos.npy``."""
    return aligned_dir(root, ep_rel, target) / f"{inner}.qpos.npy"


# ── legacy (target-less) aligned artifacts ──────────────────────────────────
# Before the layout was keyed by target these lived at <subtree>/<inner>.json and
# <subtree>/<inner>.qpos.npy — one slot for every target, so re-running with a
# different --target overwrote them in place. They are expensive (minutes per
# episode), so they are MOVED into the right target dir rather than recomputed.

def legacy_aligned_json(root: _PathLike, ep_rel: _PathLike, inner: str) -> Path:
    return episode_subtree(root, ep_rel) / f"{inner}.json"


def legacy_aligned_qpos(root: _PathLike, ep_rel: _PathLike, inner: str) -> Path:
    return episode_subtree(root, ep_rel) / f"{inner}.qpos.npy"


def legacy_aligned_target(root: _PathLike, ep_rel: _PathLike, inner: str):
    """The target a legacy aligned JSON was produced for, or None."""
    import json

    p = legacy_aligned_json(root, ep_rel, inner)
    if not p.is_file():
        return None
    try:
        blob = json.loads(p.read_text())
    except Exception:
        return None
    tgt = blob.get("target_embodiment")
    return str(tgt) if tgt else None


def migrate_legacy_aligned(root: _PathLike, ep_rel: _PathLike, inner: str):
    """Move a legacy aligned pair into ``aligned/<its own target>/``.

    Returns the target it belonged to, or None if there was nothing to migrate
    (or its target could not be determined, in which case it is left untouched —
    guessing would risk handing one robot's trajectory to another).
    """
    target = legacy_aligned_target(root, ep_rel, inner)
    if target is None:
        return None
    dest_json = aligned_json(root, ep_rel, inner, target)
    dest_npy = aligned_qpos(root, ep_rel, inner, target)
    dest_json.parent.mkdir(parents=True, exist_ok=True)
    src_json = legacy_aligned_json(root, ep_rel, inner)
    src_npy = legacy_aligned_qpos(root, ep_rel, inner)
    if not dest_json.exists():
        src_json.replace(dest_json)
    else:
        src_json.unlink()
    if src_npy.is_file():
        if not dest_npy.exists():
            src_npy.replace(dest_npy)
        else:
            src_npy.unlink()
    return target


def resolve_aligned_json(root: _PathLike, ep_rel: _PathLike, inner: str,
                         target: str) -> Path:
    """The target-keyed aligned JSON, migrating a legacy pair first if it fits.

    Use this everywhere a reader or a done-check needs the path: it keeps an
    existing dataset working without re-running the alignment, while never
    adopting a trajectory that was produced for a different robot.
    """
    dest = aligned_json(root, ep_rel, inner, target)
    if dest.is_file():
        return dest
    if legacy_aligned_json(root, ep_rel, inner).is_file():
        migrate_legacy_aligned(root, ep_rel, inner)
    return dest


def render_dir(root: _PathLike, ep_rel: _PathLike, target: str, camera: str) -> Path:
    """RoboGS render output dir: ``<subtree>/renders/<target>_<cam>``."""
    return episode_subtree(root, ep_rel) / "renders" / f"{target}_{camera}"


# ── per-episode camera extrinsics ───────────────────────────────────────────
# Extrinsics used to live only at <cei_root>/<cam>_ext_param/extrinsic.json — one
# pose per camera for the whole dataset, on the assumption that the rig never
# moves. It does: a single DROID afternoon can contain two placements, and one
# shared pose then misprojects every episode recorded after the camera was
# nudged. Estimation is now cheap and unattended (fit_cei --warm_start droid), so
# each (episode, camera) keeps its OWN pose here, beside that episode's masks and
# renders. The dataset-level path remains a fallback for older trees.

def extrinsic_dir(root: _PathLike, ep_rel: _PathLike, camera: str) -> Path:
    """Per-episode extrinsic dir: ``<subtree>/extrinsic/<cam>``."""
    return episode_subtree(root, ep_rel) / "extrinsic" / camera


def extrinsic_json(root: _PathLike, ep_rel: _PathLike, camera: str) -> Path:
    """Per-episode fitted extrinsic: ``<subtree>/extrinsic/<cam>/extrinsic.json``."""
    return extrinsic_dir(root, ep_rel, camera) / "extrinsic.json"


def extrinsic_overlay_mp4(root: _PathLike, ep_rel: _PathLike, camera: str) -> Path:
    """The fit's debug overlay video, beside its extrinsic.

    ``fit_cei`` names the overlay after the fit (``<stem>.overlay.mp4``), so for
    ``extrinsic.json`` it is ``extrinsic.overlay.mp4``.
    """
    return extrinsic_dir(root, ep_rel, camera) / "extrinsic.overlay.mp4"


def shared_extrinsic_json(cei_root: _PathLike, camera: str) -> Path:
    """Dataset-level (legacy / fallback) pose: ``<cei_root>/<cam>_ext_param/extrinsic.json``."""
    return Path(cei_root) / f"{camera}_ext_param" / "extrinsic.json"


def resolve_extrinsic_json(root: _PathLike, ep_rel: _PathLike, camera: str,
                           cei_root: _PathLike | None = None) -> Path | None:
    """This episode's pose if it has one, else the dataset-level pose, else None."""
    per_ep = extrinsic_json(root, ep_rel, camera)
    if per_ep.is_file():
        return per_ep
    if cei_root is not None:
        shared = shared_extrinsic_json(cei_root, camera)
        if shared.is_file():
            return shared
    return None
