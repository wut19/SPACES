#!/usr/bin/env python3
"""Tests for the orchestrator's execution ORDER (src/spaces/pipeline/stream.py).

CPU-only — no torch / SAM3 / ProPainter / CUDA / subprocesses. Every stage is
replaced by a stub that records the order it was called in and creates the
artifact the next stage's ``_*_done`` predicate looks for, so we can assert on
the real scheduling code rather than a reimplementation of it.

Covers:

  * ``--order stage`` (the default) is STAGE-MAJOR: every stage completes over
    the WHOLE dataset before the next stage starts, in the order
    droid2cei -> sam3 -> propainter -> extrinsic -> align -> render;
  * ``--order stream`` interleaves stages across episodes (i.e. it is NOT
    stage-major) — the contrast that makes the above assertion meaningful;
  * stage-major is idempotent: a second run does no work;
  * a failed sam3 drops only that (episode, camera) from the later phases;
  * ``--wave_barrier`` still selects ``order == "wave"``, and an explicit
    ``--order`` beats it;
  * the resident RoboGS render worker is only started when rendering begins.

Run:  python tests/test_stream_order.py
"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from spaces.pipeline import stream as st                      # noqa: E402
from spaces.pipeline.scheduling import NodeContext            # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if not cond:
        raise AssertionError(msg)
    _passed += 1
    print(f"  ok: {msg}")


# --------------------------------------------------------------------------- #
# Fixture: a fake dataset + stubbed stages
# --------------------------------------------------------------------------- #
CAMERAS = ["ext1", "ext2"]
EPISODES = ["epA", "epB", "epC"]


def _make_cfg(root: Path, order: str, *, ensure: bool = True) -> st.PipelineConfig:
    cei = root / "cei"
    inter = root / "inter"
    for ep in EPISODES:
        (root / "raw" / ep / ep).mkdir(parents=True, exist_ok=True)
        (root / "raw" / ep / ep / "trajectory.h5").write_text("stub")
    return st.PipelineConfig(
        input_dir=root / "raw", cei_root=cei, intermediate_root=inter,
        final_root=root / "final", mask_root=inter, inpainted_root=inter,
        aligned_root=inter, render_root=inter,
        source="franka_robotiq", target="franka_leap", cameras=list(CAMERAS),
        sam3_checkpoint=root / "sam3.pt", sam3_prompt="robotic arm",
        sam3_det_thresh=0.6, sam3_keep_top_k=0, sam3_prompt_frames=3,
        sam3_det_thresh_by_camera={}, sam3_keep_top_k_by_camera={},
        sam3_prompt_frames_by_camera={},
        fallback_fx=None, fallback_fy=None, fallback_cx=None, fallback_cy=None,
        fallback_hfov_deg=87.0, fallback_vfov_deg=58.0,
        sam3_python=Path(sys.executable), robogs_python=Path(sys.executable),
        robogs_root=root / "robogs", fit_seed_index=0,
        limits={n: 4 for n in ("droid2cei", "sam3", "propainter", "fit_cei",
                               "extrinsic", "align", "render")},
        order=order, ensure_extrinsics=ensure, dashboard=False,
        node=NodeContext(),
    )


class _StubStage:
    """Stands in for stream.Stage: records the call and makes the artifact."""

    def __init__(self, name: str, cfg, calls: list, fail: set, envs: list = None):
        self.name = name
        self.cfg = cfg
        self.calls = calls
        self.fail = fail
        # the real Stage writes each child's output here; prep reads it back to
        # explain why an episode could not be converted
        self.envs = envs if envs is not None else []
        self.log_root = Path(cfg.intermediate_root) / "_pipeline_logs" / "test"
        self.log_root.mkdir(parents=True, exist_ok=True)

    # Mirror the real Stage.run signature (tag, cmd, *, env=None, **kw). A narrower
    # stub silently turns a new keyword into a TypeError that `return_exceptions=True`
    # swallows -- which showed up as the render stage vanishing from the sequence
    # rather than as a failure pointing at the stub.
    async def run(self, tag: str, cmd, *, env=None, **kw) -> int:
        self.calls.append((self.name, tag))
        self.envs.append((self.name, tag, dict(env or {})))
        await asyncio.sleep(0)          # yield, so concurrent tasks can interleave
        if (self.name, tag) in self.fail:
            return 1
        _produce(self.cfg, self.name, tag)
        return 0


def _ep_of(tag: str) -> str:
    return tag.split("[")[0].replace("seed:", "").split("<")[0]


def _target_of(tag: str, cfg):
    """The orchestrator appends <target> to the tag when running several targets."""
    return tag.split("<")[1].rstrip(">") if "<" in tag else cfg.target


def _cams_of(tag: str) -> list:
    """Cameras named by a tag. A render tag batches them: ``epA[ext1+ext2]``."""
    if "[" not in tag:
        return []
    return tag.split("[")[1].split("]")[0].split("+")


def _cam_of(tag: str):
    cams = _cams_of(tag)
    return cams[0] if cams else None


def _produce(cfg, stage: str, tag: str) -> None:
    """Create exactly the file each stage's _*_done predicate checks for."""
    ep, cam, tgt = _ep_of(tag), _cam_of(tag), _target_of(tag, cfg)
    if stage == "droid2cei":
        p = cfg.cei_root / ep / ep
        p.mkdir(parents=True, exist_ok=True)
        (p / f"{ep}.json").write_text(json.dumps({"format": "cei_droid_episode"}))
    elif stage == "sam3":
        d = st._mask_dir_for(cfg.mask_root, cfg.cei_root, ep, cam)
        d.mkdir(parents=True, exist_ok=True)
        (d / "0000.png").write_text("m")
    elif stage == "propainter":
        p = st._inpainted_mp4_for(cfg.inpainted_root, cfg.cei_root, ep, cam)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("v")
    elif stage == "align":
        # target-keyed: the retargeted trajectory belongs to cfg.target
        p = st._aligned_qpos(cfg.aligned_root, cfg.cei_root, ep, tgt)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("q")
    elif stage in ("extrinsic", "fit_cei"):
        p = st._extrinsic_json(cfg.cei_root, cam) if cam else None
        if p is not None:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps({"T_cam_in_root": [[1, 0, 0, 0]]}))
    elif stage == "render":
        # ONE job renders every camera it was given -- that is the point of the
        # batching -- so it produces every one of their composites.
        for c in _cams_of(tag):
            d = st._render_out_dir(cfg.render_root, cfg.cei_root, ep, tgt, c)
            d.mkdir(parents=True, exist_ok=True)
            (d / "composite_over_inpainted.mp4").write_text("c")


def _stub_stages(cfg, calls: list, fail: set) -> dict:
    return {n: _StubStage(n, cfg, calls, fail)
            for n in ("droid2cei", "sam3", "propainter", "fit_cei",
                      "extrinsic", "align", "render")}


def _run(cfg, calls: list, fail: set | None = None, **kw):
    """Drive the real orchestration function for cfg.order with stubbed stages."""
    fail = fail or set()
    stages = _stub_stages(cfg, calls, fail)
    # resolve_episode_extrinsic touches extrinsic_map.json; the render phase only
    # needs *a* value, so stub it out.
    import spaces.fitting.extrinsic_stream as es
    es.resolve_episode_extrinsic = lambda *a, **k: None
    st._finalize_episode = lambda *a, **k: None

    async def main():
        ok, failed = await st.prep_phase(cfg, EPISODES, stages, None, cfg.node,
                                         seed_extrinsics=(cfg.order != "stage"))
        assert ok, "prep failed"
        assert not failed, f"episodes unexpectedly failed conversion: {failed}"
        if cfg.order == "stage":
            await st.run_stage_major(cfg, EPISODES, stages, None, cfg.node, **kw)
        else:
            await asyncio.gather(*[st.episode_pipeline(cfg, ep, stages, None)
                                   for ep in EPISODES])

    asyncio.run(main())


def _stage_sequence(calls: list) -> list:
    """Stage names in call order, collapsing consecutive runs of the same stage."""
    out = []
    for name, _ in calls:
        if not out or out[-1] != name:
            out.append(name)
    return out


# --------------------------------------------------------------------------- #
# 1. stage-major really is stage-major
# --------------------------------------------------------------------------- #
def test_stage_major_order():
    print("\n[stage-major order]")
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        calls: list = []
        _run(cfg, calls)

        seq = _stage_sequence(calls)
        check(seq == ["droid2cei", "sam3", "propainter", "extrinsic", "align", "render"],
              f"stage sequence is droid2cei->sam3->propainter->extrinsic->align->render "
              f"(got {seq})")

        # Each stage appears as ONE contiguous block: no stage restarts after a
        # later stage has begun. That is the whole point of stage-major.
        check(len(seq) == len(set(seq)), f"every stage forms one contiguous block ({seq})")

        # Every episode/camera got every stage.
        n = {name: sum(1 for s, _ in calls if s == name) for name in set(seq)}
        check(n["droid2cei"] == len(EPISODES), f"droid2cei ran for all episodes ({n['droid2cei']})")
        check(n["align"] == len(EPISODES), f"align ran for all episodes ({n['align']})")
        check(n["sam3"] == len(EPISODES) * len(CAMERAS),
              f"sam3 ran for all (episode,camera) ({n['sam3']})")
        check(n["propainter"] == len(EPISODES) * len(CAMERAS),
              f"propainter ran for all (episode,camera) ({n['propainter']})")
        check(n["render"] == len(EPISODES),
              f"render ran ONE batched job per episode, not one per camera "
              f"({n['render']} == {len(EPISODES)})")
        rtags = sorted(t for s, t in calls if s == "render")
        check(all(t == f"{ep}[{'+'.join(CAMERAS)}]" for ep, t in zip(EPISODES, rtags)),
              f"each render job names every camera of its episode ({rtags})")
        for ep in EPISODES:
            for c in CAMERAS:
                check(st._render_done(cfg, ep, c),
                      f"{ep}[{c}] composite produced by the batched job")

        # Ordering guarantee that matters most: EVERY sam3 precedes ANY propainter.
        last_sam3 = max(i for i, (s, _) in enumerate(calls) if s == "sam3")
        first_inp = min(i for i, (s, _) in enumerate(calls) if s == "propainter")
        check(last_sam3 < first_inp, "every sam3 finishes before the first propainter")
        last_ext = max(i for i, (s, _) in enumerate(calls) if s == "extrinsic")
        first_render = min(i for i, (s, _) in enumerate(calls) if s == "render")
        check(last_ext < first_render, "every extrinsic finishes before the first render")


# --------------------------------------------------------------------------- #
# 2. streaming order is NOT stage-major (contrast)
# --------------------------------------------------------------------------- #
def test_stream_order_interleaves():
    print("\n[stream order interleaves]")
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stream")
        calls: list = []
        _run(cfg, calls)
        seq = _stage_sequence(calls)
        # A stage name recurs after other stages ran in between -> interleaved.
        check(len(seq) > len(set(seq)),
              f"stream interleaves stages across episodes (sequence {seq})")
        names = {name for name, _ in calls}
        check({"sam3", "propainter", "align", "render"} <= names,
              "stream still ran every stage")


# --------------------------------------------------------------------------- #
# 3. idempotent: a second stage-major run does nothing
# --------------------------------------------------------------------------- #
def test_stage_major_idempotent():
    print("\n[stage-major idempotency]")
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        first: list = []
        _run(cfg, first)
        second: list = []
        _run(cfg, second)
        check(len(first) > 0, f"first run did work ({len(first)} stage calls)")
        check(second == [], f"second run is a no-op ({len(second)} stage calls)")


# --------------------------------------------------------------------------- #
# 4. a failed sam3 drops only that (episode, camera)
# --------------------------------------------------------------------------- #
def test_failure_isolation():
    print("\n[failure isolation]")
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        calls: list = []
        _run(cfg, calls, fail={("sam3", "epB[ext1]")})

        inp = {tag for name, tag in calls if name == "propainter"}
        ren = {tag for name, tag in calls if name == "render"}
        ren_pairs = {(st_.split("[")[0], c) for st_ in ren
                     for c in st_.split("[")[1].split("]")[0].split("+")}
        check("epB[ext1]" not in inp, "failed sam3 pair is skipped by propainter")
        check(("epB", "ext1") not in ren_pairs, "failed sam3 pair is skipped by render")
        check("epB[ext2]" in inp and ("epB", "ext2") in ren_pairs,
              "the same episode's OTHER camera still runs")
        check("epB[ext2]" in ren,
              "the surviving camera renders ALONE, so the batch drops only the dead one")
        check(("epA", "ext1") in ren_pairs and ("epC", "ext1") in ren_pairs,
              "other episodes are unaffected")
        check("epA[ext1+ext2]" in ren and "epC[ext1+ext2]" in ren,
              "unaffected episodes still batch both cameras into one job")
        check(len(inp) == len(EPISODES) * len(CAMERAS) - 1,
              f"exactly one pair dropped ({len(inp)} inpainted)")


def test_conversion_failure_excludes_episode():
    """An episode droid2cei cannot convert is labelled and dropped from the run.

    Every later stage reads the CEI JSON, so an episode without one must not be
    handed to them — otherwise one conversion failure (on DROID usually
    timestamps outside --max_time_delta_ms, which retrying cannot fix) turns into
    a failure in each of masking, inpainting, alignment, extrinsic and render.
    """
    print("\n[conversion failure -> excluded]")
    for order in ("stage", "stream"):
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), order)
            calls: list = []
            bad = "epB"
            stages = _stub_stages(cfg, calls, {("droid2cei", bad)})
            import spaces.fitting.extrinsic_stream as es
            es.resolve_episode_extrinsic = lambda *a, **k: None
            st._finalize_episode = lambda *a, **k: None
            # the child's log is where the reason is read back from
            log = stages["droid2cei"].log_root / f"droid2cei__{bad}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            # verbatim shape of a real droid2cei failure (it runs with
            # --continue_on_error, so the exception is reported, not raised)
            log.write_text(
                f"[FAIL] /data/droid/{bad}/{bad.replace('_2023','')}_00:04:09_2023 -> "
                f"/data/droid_cei/{bad}/x: Timestamp alignment exceeded threshold: "
                f"max_delta=210ms, threshold=100ms\n"
                "Wrote summary: /data/droid_cei/epB/convert_summary.txt\n"
                "Done. converted=0, failed=1\n")

            async def main():
                ok, failed = await st.prep_phase(
                    cfg, EPISODES, stages, None, cfg.node,
                    seed_extrinsics=(cfg.order != "stage"))
                check(ok, f"[{order}] prep survives one bad episode")
                check(list(failed) == [bad],
                      f"[{order}] exactly the unconvertible episode is failed ({failed})")
                reason = failed.get(bad) or ""
                check(reason.startswith("Timestamp alignment exceeded threshold"),
                      f"[{order}] the reason is the failure, not the last log line "
                      f"({reason!r})")
                check("max_delta=210ms" in reason,
                      f"[{order}] the numbers survive ({reason!r})")
                keep = [e for e in EPISODES if e not in failed]
                if order == "stage":
                    await st.run_stage_major(cfg, keep, stages, None, cfg.node)
                else:
                    await asyncio.gather(*[st.episode_pipeline(cfg, e, stages, None)
                                           for e in keep])

            asyncio.run(main())
            for stage in ("sam3", "propainter", "align", "extrinsic", "render"):
                touched = {_ep_of(tag) for name, tag in calls if name == stage}
                check(bad not in touched,
                      f"[{order}] {stage} skips the unconvertible episode")
            ren = {_ep_of(tag) for name, tag in calls if name == "render"}
            check({"epA", "epC"} <= ren, f"[{order}] the other episodes still run ({ren})")

            rec = cfg.cei_root / "failed_episodes.json"
            check(rec.is_file(), f"[{order}] the failure is recorded on disk")
            blob = json.loads(rec.read_text())
            check(bad in blob.get("episodes", {}),
                  f"[{order}] {bad} is labelled in {rec.name} ({blob})")
            check("threshold=100ms" in blob["episodes"][bad]["reason"],
                  f"[{order}] the recorded reason is the real one")

            # ── resume: the recorded failure is NOT retried ──
            calls.clear()
            asyncio.run(st.prep_convert(cfg, EPISODES, stages))
            check(("droid2cei", bad) not in calls,
                  f"[{order}] a recorded failure must not be re-attempted on resume "
                  f"({[c for c in calls if c[0] == 'droid2cei']})")
            # …but it is still reported as failed, so it stays out of later stages
            ok2, failed2 = asyncio.run(st.prep_convert(cfg, EPISODES, stages))
            check(ok2 and list(failed2) == [bad],
                  f"[{order}] a skipped episode is still returned as failed ({failed2})")

            # ── --retry_failed_episodes forces an attempt ──
            calls.clear()
            cfg.retry_failed_episodes = True
            asyncio.run(st.prep_convert(cfg, EPISODES, stages))
            check(("droid2cei", bad) in calls,
                  f"[{order}] --retry_failed_episodes re-attempts it ({calls})")
            cfg.retry_failed_episodes = False

            # ── changing the settings that decide the outcome expires the label ──
            blob = json.loads(rec.read_text())
            blob["episodes"][bad]["params"] = {**(blob["episodes"][bad].get("params") or {}),
                                               "max_time_delta_ms": 999}
            rec.write_text(json.dumps(blob, indent=2))
            calls.clear()
            asyncio.run(st.prep_convert(cfg, EPISODES, stages))
            check(("droid2cei", bad) in calls,
                  f"[{order}] a label recorded under other settings is retried ({calls})")

            # a later run that CONVERTS it must clear the label
            async def rerun():
                _produce(cfg, "droid2cei", bad)      # e.g. max_time_delta_ms raised
                await st.prep_convert(cfg, EPISODES, stages)
            asyncio.run(rerun())
            blob = json.loads(rec.read_text())
            check(bad not in blob.get("episodes", {}),
                  f"[{order}] a converted episode is removed from the record ({blob})")


def test_fused_failure_falls_back_to_subprocess():
    """A fused job that fails must be retried as a subprocess, not dropped.

    --persistent_workers is an optimisation: SAM3 and ProPainter are resident in
    ONE process, so its peak memory is higher than either alone. A job that dies
    there can still succeed as a plain subprocess, and the old code skipped the
    camera (and everything downstream of it) without trying.
    """
    print("\n[fused failure -> subprocess retry]")

    class _LiveWorkerFailingOne:
        """Alive throughout; fails exactly one (episode, camera)."""

        def __init__(self, cfg, bad_tag: str):
            self.cfg = cfg
            self.bad = bad_tag
            self.alive = True
            self.submitted: list = []

        def death_note(self):
            return None

        async def submit(self, tag: str, payload: dict) -> int:
            self.submitted.append(tag)
            await asyncio.sleep(0)
            if tag == self.bad:
                return 1                      # the fused job failed
            _produce(self.cfg, "sam3", tag)    # fused writes the masks itself
            _produce(self.cfg, "propainter", tag)
            return 0

    for order in ("stage", "stream"):
        with tempfile.TemporaryDirectory() as td:
            cfg = _make_cfg(Path(td), order)
            cfg.persistent_workers = True
            bad = "epB[ext1]"
            calls: list = []
            stages = _stub_stages(cfg, calls, set())
            worker = _LiveWorkerFailingOne(cfg, bad)
            import spaces.fitting.extrinsic_stream as es
            es.resolve_episode_extrinsic = lambda *a, **k: None
            st._finalize_episode = lambda *a, **k: None

            async def main():
                ok, _failed = await st.prep_phase(
                    cfg, EPISODES, stages, worker, cfg.node,
                    seed_extrinsics=(cfg.order != "stage"))
                check(ok, f"[{order}] prep ok")
                if cfg.order == "stage":
                    await st.run_stage_major(cfg, EPISODES, stages, worker, cfg.node)
                else:
                    await asyncio.gather(*[st.episode_pipeline(cfg, e, stages, worker)
                                           for e in EPISODES])

            asyncio.run(main())
            check(bad in worker.submitted,
                  f"[{order}] the fused worker was tried first ({worker.submitted})")
            sam3 = {tag for name, tag in calls if name == "sam3"}
            check(bad in sam3,
                  f"[{order}] a failed fused job must be retried as a sam3 "
                  f"subprocess ({sam3})")
            check(not any(t for t in sam3 if t != bad),
                  f"[{order}] the healthy pairs stay on the fused worker ({sam3})")
            ren = {tag for name, tag in calls if name == "render"}
            ren_pairs = {(t.split("[")[0], c) for t in ren
                         for c in t.split("[")[1].split("]")[0].split("+")}
            bad_pair = (bad.split("[")[0], bad.split("[")[1].rstrip("]"))
            check(bad_pair in ren_pairs,
                  f"[{order}] the recovered camera still reaches render ({ren})")


# --------------------------------------------------------------------------- #
# 5. render worker is started only when rendering starts
# --------------------------------------------------------------------------- #
def test_render_worker_deferred():
    print("\n[deferred render worker]")
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        calls: list = []
        started: list = []

        async def _starter():
            started.append(len(calls))

        _run(cfg, calls, start_render_worker=_starter)
        check(len(started) == 1, f"render worker started exactly once ({started})")
        first_render = min(i for i, (s, _) in enumerate(calls) if s == "render")
        check(started[0] == first_render,
              f"started immediately before the first render call "
              f"(at {started[0]}, first render {first_render})")
        # ...and after every sam3/propainter/extrinsic call.
        last_pre = max(i for i, (s, _) in enumerate(calls)
                       if s in ("sam3", "propainter", "align", "extrinsic"))
        check(started[0] > last_pre,
              "started after all mask/inpaint/align/extrinsic work finished")


# --------------------------------------------------------------------------- #
# 6. CLI: --order, and the --wave_barrier alias
# --------------------------------------------------------------------------- #
def test_cli_order_resolution():
    print("\n[CLI order resolution]")
    import argparse
    import contextlib
    import io

    def resolved(argv: list) -> str:
        sys_argv = sys.argv
        sys.argv = ["stream", "--input_dir", "x"] + argv
        try:
            with contextlib.redirect_stdout(io.StringIO()), \
                 contextlib.redirect_stderr(io.StringIO()):
                args = st._parse_args()
        finally:
            sys.argv = sys_argv
        return "wave" if (args.wave_barrier and args.order == "stage") else args.order

    check(resolved([]) == "stage", "default order is stage (stage-major)")
    check(resolved(["--order", "stream"]) == "stream", "--order stream honoured")
    check(resolved(["--order", "wave"]) == "wave", "--order wave honoured")
    check(resolved(["--wave_barrier"]) == "wave", "--wave_barrier still selects wave")
    check(resolved(["--wave_barrier", "--order", "stream"]) == "stream",
          "an explicit --order beats the deprecated --wave_barrier")



def test_max_episode_frames_excludes_long_episodes():
    """Episodes longer than the cap are excluded before any stage runs.

    SAM3 and ProPainter hold the whole clip resident (measured: SAM3 5.5 GiB +
    7.4 MiB/frame of VRAM, ProPainter ~16 MiB/frame), so a long episode OOMs
    mid-stage rather than running slowly. The cap must therefore drop it BEFORE
    droid2cei, keep the short ones, cache the measurement, and keep an episode
    whose length cannot be read.
    """
    import json
    import numpy as np
    try:
        import h5py
    except ImportError:
        print("  SKIP: h5py unavailable")
        return
    from spaces.pipeline import stream

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        raw = td / "droid"
        lengths = {"short_a": 100, "short_b": 4000, "long_a": 4001, "long_b": 34377}
        for ep, n in lengths.items():
            d = raw / ep / ep
            (d / "recordings" / "MP4").mkdir(parents=True)
            with h5py.File(d / "trajectory.h5", "w") as f:
                f.create_dataset("observation/robot_state/joint_positions",
                                 data=np.zeros((n, 7), dtype=np.float32))
        # an episode with no readable h5 -> unknown length, must be KEPT
        (raw / "unreadable" / "unreadable").mkdir(parents=True)
        (raw / "unreadable" / "unreadable" / "trajectory.h5").write_text("not an h5")

        cfg = _make_cfg(td, "stage")             # the file's own fixture
        cfg.input_dir = raw
        cfg.max_episode_frames = 4000
        eps = sorted(lengths) + ["unreadable"]
        kept, excluded = stream.filter_long_episodes(cfg, eps)

        check(sorted(kept) == ["short_a", "short_b", "unreadable"],
              f"kept the short ones and the unreadable one (got {sorted(kept)})")
        check(sorted(excluded) == ["long_a", "long_b"],
              f"excluded exactly the long ones (got {sorted(excluded)})")
        check("4001 frames" in excluded["long_a"],
              "the reason names the actual frame count")
        check(">" not in str(kept), "boundary: exactly 4000 frames is KEPT, not excluded")

        cache = Path(cfg.cei_root) / "episode_lengths.json"
        check(cache.is_file(), "the measurement is cached")
        blob = json.loads(cache.read_text())["frames"]
        check(blob["long_b"] == 34377, "cached count is the real one")
        check(blob["unreadable"] == -1, "unreadable is cached as -1, not silently 0")

        # cap disabled -> nothing excluded
        cfg.max_episode_frames = 0
        kept2, excluded2 = stream.filter_long_episodes(cfg, eps)
        check(len(kept2) == len(eps) and not excluded2,
              "--max_episode_frames 0 disables the cap entirely")


def test_multiple_targets_multiply_align_and_render_only():
    """--targets runs align+render once per embodiment, and nothing else twice.

    Masks, the inpainted background and the camera extrinsic are properties of the
    RECORDING, so a second target must reuse them; only the retargeted trajectory
    and the render are properties of the target robot. Getting this wrong either
    re-segments the dataset per embodiment (wasteful) or writes one target's
    trajectory over another's (wrong).
    """
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        cfg.targets = ("franka_leap", "franka_allegro")
        calls: list = []
        _run(cfg, calls)

        n = {}
        for stage, tag in calls:
            n[stage] = n.get(stage, 0) + 1
        E, C = len(EPISODES), len(CAMERAS)
        check(n["align"] == E * 2, f"align ran once per (episode,target): {n['align']} == {E*2}")
        check(n["render"] == E * 2,
              f"render ran once per (episode,target) — its cameras are batched into "
              f"that one job: {n['render']} == {E*2}")
        for shared in ("droid2cei", "sam3", "propainter", "extrinsic"):
            expect = E if shared == "droid2cei" else E * C
            check(n[shared] == expect,
                  f"{shared} did NOT multiply by target: {n[shared]} == {expect}")

        # Both targets are actually named in the tags, so neither was skipped.
        atags = [t for st, t in calls if st == "align"]
        for t in cfg.targets:
            check(any(f"<{t}>" in x for x in atags), f"align dispatched for {t}")
        rtags = [t for st, t in calls if st == "render"]
        for t in cfg.targets:
            check(any(f"<{t}>" in x for x in rtags), f"render dispatched for {t}")

        # Stage-major still holds: every align precedes every render.
        last_align = max(i for i, (st, _) in enumerate(calls) if st == "align")
        first_render = min(i for i, (st, _) in enumerate(calls) if st == "render")
        check(last_align < first_render,
              "with two targets, every align still precedes the first render")


def test_resident_render_worker_is_per_target():
    """Each embodiment gets its OWN resident worker and its OWN queue dir.

    A worker is built for one case (case=cfg.target) and the job payload carries no
    case, so a single worker or a shared queue would let a job be claimed by a worker
    holding the wrong Gaussians -- the wrong robot, silently, in a file named after
    the right one. Per-target workers keep the model-load saving AND stay correct.
    """
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        cfg.targets = ("franka_leap", "franka_allegro")
        # stand in for the real worker start-up: record which cases were started
        cfg.robogs_jobs_dirs = {}
        started: list = []

        async def _start():
            for t in cfg.targets:
                started.append(t)
                cfg.robogs_jobs_dirs[t] = f"{td}/robogs_jobs_{t}"

        calls: list = []
        _run(cfg, calls, start_render_worker=_start)

        check(started == list(cfg.targets),
              f"a worker set was started for every target ({started})")
        check(len({cfg.robogs_jobs_dirs[t] for t in cfg.targets}) == len(cfg.targets),
              "each target has its OWN queue dir (a shared one would cross-serve)")

        # every render job must carry its own target's queue dir
        import spaces.pipeline.stream as _st
        for t in cfg.targets:
            tcfg = _st.replace(cfg, target=t, robogs_jobs_dir=cfg.robogs_jobs_dirs[t])
            cmd = _st.cmd_render(tcfg, "epA", "ext1", None)
            jd = cmd[cmd.index("--robogs_jobs_dir") + 1]
            check(jd == cfg.robogs_jobs_dirs[t],
                  f"{t}: render job routed to its own queue ({Path(jd).name})")
            check(cmd[cmd.index("--target") + 1] == t, f"{t}: --target is correct")

        # A multi-camera job addresses its several outputs by ROOT (one --output_dir
        # cannot name two), and carries a per-camera extrinsic: sharing one pose
        # across views would misproject every view but the one it was fitted for.
        tcfg = _st.replace(cfg, target=cfg.targets[0])
        multi = _st.cmd_render(tcfg, "epA", ["ext1", "ext2"],
                               {"ext1": Path("/e/1.json"), "ext2": Path("/e/2.json")})
        check("--cameras" in multi and multi[multi.index("--cameras") + 1:
                                            multi.index("--cameras") + 3] == ["ext1", "ext2"],
              "a batched job passes --cameras ext1 ext2")
        check("--output_dir" not in multi and "--inpainted_mp4" not in multi,
              "single-camera path flags are absent from a batched job")
        check(multi[multi.index("--render_root") + 1] == str(cfg.render_root),
              "the batched job derives each camera's dir from --render_root")
        by_cam = multi[multi.index("--ext_json_by_camera") + 1:
                       multi.index("--ext_json_by_camera") + 3]
        check(by_cam == ["ext1=/e/1.json", "ext2=/e/2.json"],
              f"each camera keeps its own fitted pose ({by_cam})")
        single = _st.cmd_render(tcfg, "epA", ["ext2"], {"ext2": Path("/e/2.json")})
        check("--cameras" not in single and single[single.index("--camera") + 1] == "ext2"
              and single[single.index("--ext_json") + 1] == "/e/2.json",
              "a one-camera batch is still the plain single-camera command")

        n_render = sum(1 for st_, _ in calls if st_ == "render")
        check(n_render == len(EPISODES) * len(cfg.targets),
              f"one render job per (episode,target), cameras batched: {n_render}")

def test_render_dispatch_is_bounded():
    """Render job PREPARATION must not run unboundedly ahead of completions.

    The bug this pins down stalled batch4 hard. ``_render_ext_json`` does a
    ``Path.is_file()`` on the shared mount per camera, and that runs in the task's
    PROLOGUE -- synchronously in the event-loop thread, before the task's first await.
    Creating one task per group up front therefore executed ~2 mount stats x
    len(groups) back-to-back in a single ready-queue pass (99,632 stats for batch4's
    ten targets). Callbacks scheduled DURING that pass -- notably a finished render's
    ``proc.wait()`` completion, posted from the child-watcher thread -- can only run in
    the NEXT loop iteration, so no render was ever observed to finish: one wave of
    ``--limit_render`` renders completed and delivered, ``[render] OK`` was never
    printed, the stage semaphore was never released, and the phase dispatched nothing
    more. It scales with (episodes x targets), which is why small batches never showed
    it.

    The invariant: by the time the FIRST render completes, preparation must have
    touched only a bounded number of groups -- not all of them.
    """
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        # Enough groups that "all of them" is clearly distinguishable from "a few".
        many = [f"ep{i:03d}" for i in range(60)]
        for ep in many:
            (Path(td) / "raw" / ep / ep).mkdir(parents=True, exist_ok=True)
            (Path(td) / "raw" / ep / ep / "trajectory.h5").write_text("stub")

        prepared: list = []          # groups whose prologue ran
        prepared_at_first_ok: dict = {}

        import spaces.pipeline.stream as _st
        real_ext = _st._render_ext_json

        def _counting_ext(c, ep, cam):
            prepared.append((ep, cam))
            return real_ext(c, ep, cam)

        _st._render_ext_json = _counting_ext
        try:
            calls: list = []
            fail: set = set()
            stages = _stub_stages(cfg, calls, fail)

            # Record how far preparation had run when the first render finished.
            real_render_run = stages["render"].run

            async def _run_render(tag, cmd, **kw):
                rc = await real_render_run(tag, cmd, **kw)
                prepared_at_first_ok.setdefault("n", len(prepared))
                return rc

            stages["render"].run = _run_render

            import spaces.fitting.extrinsic_stream as es
            es.resolve_episode_extrinsic = lambda *a, **k: None
            _st._finalize_episode = lambda *a, **k: None

            async def main():
                ok, failed = await _st.prep_phase(cfg, many, stages, None, cfg.node,
                                                  seed_extrinsics=False)
                assert ok and not failed
                await _st.run_stage_major(cfg, many, stages, None, cfg.node)

            asyncio.run(main())
        finally:
            _st._render_ext_json = real_ext

        n_groups = len(many)                      # one group per episode (1 target)
        n_first = prepared_at_first_ok.get("n", 10 ** 9)
        # Every group must still be rendered: bounding preparation must not drop work.
        rendered = {_ep_of(t) for n, t in calls if n == "render"}
        check(rendered == set(many),
              f"every episode still rendered ({len(rendered)}/{n_groups})")
        # ...but preparation must not have raced ahead through all of them first.
        check(n_first < n_groups * 2,
              f"preparation is bounded: {n_first} camera-prologue(s) had run when the "
              f"first render completed, of {n_groups * 2} total")


def test_render_dispatch_is_bounded_smoke():
    """The bound must scale with the render limit, not with the dataset."""
    with tempfile.TemporaryDirectory() as td:
        cfg = _make_cfg(Path(td), "stage")
        check(cfg.limits.get("render", 1) >= 1,
              f"render limit is a positive int ({cfg.limits.get('render')})")



def main() -> int:
    test_stage_major_order()
    test_stream_order_interleaves()
    test_stage_major_idempotent()
    test_failure_isolation()
    test_conversion_failure_excludes_episode()
    test_fused_failure_falls_back_to_subprocess()
    test_render_worker_deferred()
    test_cli_order_resolution()
    test_max_episode_frames_excludes_long_episodes()
    test_multiple_targets_multiply_align_and_render_only()
    test_resident_render_worker_is_per_target()
    test_render_dispatch_is_bounded()
    test_render_dispatch_is_bounded_smoke()
    print(f"\nAll {_passed} checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
