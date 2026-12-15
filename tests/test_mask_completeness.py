#!/usr/bin/env python
"""The resume predicate rejects INCOMPLETE SAM3 mask dirs (CPU, no GPU deps).

SAM3 writes one mask per frame. A run killed part-way leaves a directory that "has
masks", and the predicate used to accept it -- so the sam3 stage reported nothing to
do while ProPainter, which indexes a mask per video frame, died with a bare
``IndexError`` on every retry. Measured on batch3: 75 of 19,932 pairs, one holding a
single mask for 409 frames.

Detection has to be AUTOMATIC (the orchestrator must redo them itself, not wait for
someone to run a repair script) and cheap (the predicate runs per pair on a network
mount), which is why the expected count is cached rather than read per probe.

Checked here: complete accepted, short rejected, empty rejected, and -- the case that
must not regress -- an UNKNOWN count falls back to the old existence test, so a
missing or unreadable cache cannot condemn a whole dataset to recompute.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

import spaces.pipeline.stream as st  # noqa: E402
from spaces import layout  # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _fixture(tmp: Path, n_frames: int, n_masks: dict, write_cache: bool = True):
    """A CEI root + mask root for one episode, with n_masks[cam] masks written."""
    ep = "Ep_A"
    cei = tmp / "cei"
    inter = tmp / "inter"
    inner = cei / ep / ep
    inner.mkdir(parents=True)
    (inner / f"{ep}.json").write_text(json.dumps({
        "format": "cei_droid_episode",
        "frames": [{"qpos": [0] * 8} for _ in range(n_frames)],
    }))
    for cam, n in n_masks.items():
        d = layout.mask_dir(inter, Path(ep) / ep, cam)
        d.mkdir(parents=True)
        for i in range(n):
            (d / f"{i:05d}.png").write_bytes(b"x")
    if write_cache:
        (cei / "cei_frame_counts.json").write_text(json.dumps(
            {"format": "cei_frame_counts", "frames": {f"{ep}/{ep}": n_frames}}))
    cfg = st.replace(_cfg_stub(), cei_root=cei, mask_root=inter, intermediate_root=inter)
    st._CEI_FRAMES_CACHE.clear()          # the cache is memoised per root
    return cfg, ep


def _cfg_stub():
    from spaces.pipeline.scheduling import NodeContext
    root = Path("/nonexistent")
    return st.PipelineConfig(
        input_dir=root, cei_root=root, intermediate_root=root, final_root=root,
        mask_root=root, inpainted_root=root, aligned_root=root, render_root=root,
        source="franka_robotiq", target="franka_leap", cameras=["ext1", "ext2"],
        sam3_checkpoint=root, sam3_prompt="robotic arm", sam3_det_thresh=0.6,
        sam3_keep_top_k=0, sam3_prompt_frames=3, sam3_det_thresh_by_camera={},
        sam3_keep_top_k_by_camera={}, sam3_prompt_frames_by_camera={},
        fallback_fx=None, fallback_fy=None, fallback_cx=None, fallback_cy=None,
        fallback_hfov_deg=87.0, fallback_vfov_deg=58.0,
        sam3_python=Path(sys.executable), robogs_python=Path(sys.executable),
        robogs_root=root, fit_seed_index=0,
        limits={n: 1 for n in ("droid2cei", "sam3", "propainter", "fit_cei",
                               "extrinsic", "align", "render")},
        order="stage", ensure_extrinsics=False, dashboard=False, node=NodeContext(),
    )


def test_completeness() -> None:
    print("[test] _mask_done requires one mask per frame")
    with tempfile.TemporaryDirectory() as t:
        cfg, ep = _fixture(Path(t), 316, {"ext1": 316, "ext2": 38})
        check(st._mask_done(cfg, ep, "ext1"),
              "316 masks for 316 frames -> done")
        check(not st._mask_done(cfg, ep, "ext2"),
              "38 masks for 316 frames -> NOT done (the batch3 failure mode)")


def test_empty_and_absent() -> None:
    print("[test] empty and absent mask dirs are not done")
    with tempfile.TemporaryDirectory() as t:
        cfg, ep = _fixture(Path(t), 100, {"ext1": 0})
        check(not st._mask_done(cfg, ep, "ext1"), "0 masks -> not done")
        check(not st._mask_done(cfg, ep, "ext2"), "no mask dir at all -> not done")


def test_unknown_count_falls_back() -> None:
    """A missing cache must not force a dataset-wide SAM3 re-run."""
    print("[test] unknown frame count falls back to the existence test")
    with tempfile.TemporaryDirectory() as t:
        cfg, ep = _fixture(Path(t), 316, {"ext1": 38}, write_cache=False)
        check(st._mask_done(cfg, ep, "ext1"),
              "no cache -> 38 masks still counts as done (old behaviour, no mass redo)")
    with tempfile.TemporaryDirectory() as t:
        cfg, ep = _fixture(Path(t), 316, {"ext1": 38})
        (Path(cfg.cei_root) / "cei_frame_counts.json").write_text(json.dumps(
            {"format": "cei_frame_counts", "frames": {f"{ep}/{ep}": -1}}))
        st._CEI_FRAMES_CACHE.clear()
        check(st._mask_done(cfg, ep, "ext1"),
              "unreadable episode (-1) -> falls back rather than condemning it")


def test_cache_build_roundtrip() -> None:
    print("[test] build_cei_frame_counts measures and caches")
    with tempfile.TemporaryDirectory() as t:
        cfg, ep = _fixture(Path(t), 207, {"ext1": 207}, write_cache=False)
        got = st.build_cei_frame_counts(cfg, [ep])
        check(got.get(f"{ep}/{ep}") == 207, f"measured 207 frames ({got})")
        path = Path(cfg.cei_root) / "cei_frame_counts.json"
        check(path.is_file(), "wrote cei_frame_counts.json")
        st._CEI_FRAMES_CACHE.clear()
        check(st.cei_frame_counts(cfg.cei_root).get(f"{ep}/{ep}") == 207,
              "reads back from disk")
        check(st._mask_done(cfg, ep, "ext1"), "predicate uses the freshly built cache")


def main() -> int:
    test_completeness()
    test_empty_and_absent()
    test_unknown_count_falls_back()
    test_cache_build_roundtrip()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
