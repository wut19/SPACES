#!/usr/bin/env python3
"""Unit test for spaces.fitting.extrinsic_stream (CPU, no GPU / no torch fit).

Stubs the overlap metric (``compute_episode_iou``) and the fit function so the
two-tier copy/auto/gui decision, the episode->extrinsic mapping, the file lock
and the renderer-facing resolver can be exercised deterministically and fast.

Two-tier rule vs the best pooled extrinsic's ``fit_iou`` (defaults min_iou=0.35,
copy_ratio=0.9, gui_ratio=0.8):

    overlap >= max(min_iou, 0.9*fit_iou)  -> COPY
    overlap >= max(min_iou, 0.8*fit_iou)  -> AUTO refit (finetune from pooled pose)
    below                                 -> WARM-START GUI refit
"""
from __future__ import annotations

import json
import sys
import threading
import tempfile
from pathlib import Path

from spaces.fitting import extrinsic_stream as xs

T_IDENTITY = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1.0], [0, 0, 0, 1]]
THR = xs.Thresholds(min_iou=0.35, copy_ratio=0.9, gui_ratio=0.8)
CFG = xs.EvalCfg(n_select=6, n_points_per_link=500, device="cpu")
# shared fit_iou=0.70 -> copy_thr=0.63, gui_thr=0.56


def _write_ext(path: Path, iou: float) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "T_cam_in_urdf_root": T_IDENTITY,
        "intrinsics": {"fx": 300, "fy": 300, "cx": 320, "cy": 240,
                       "width": 640, "height": 480},
        "fit_stats": {"iou_final": iou},
    }))


def _mk_episode(root: Path, name: str) -> Path:
    ep = root / name / f"{name}.json"
    ep.parent.mkdir(parents=True, exist_ok=True)
    ep.write_text("{}")
    return ep


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="ext_stream_test_"))
    cam = "ext1"
    masks = tmp / "masks"
    masks.mkdir()
    _write_ext(xs.shared_extrinsic_path(tmp, cam), 0.70)

    scores: dict[tuple, float] = {}   # (episode_stem, resolved_ext_path) -> iou

    def fake_iou(episode_json, camera, ext_json, masks_dir, **kw):
        key = (Path(episode_json).stem, str(Path(ext_json).resolve()))
        return {"iou": scores.get(key, 0.0), "n_frames": 5, "selected": [0]}

    xs.compute_episode_iou = fake_iou
    shared_key = str(xs.shared_extrinsic_path(tmp, cam).resolve())

    def set_shared(ep_stem: str, iou: float) -> None:
        scores[(ep_stem, shared_key)] = iou

    fit_log: list[tuple] = []

    def fake_fit(episode_json, camera, out_path, mode, init_ext):
        _write_ext(Path(out_path), 0.60)
        fit_log.append((Path(episode_json).stem, mode, None if init_ext is None
                        else str(Path(init_ext).resolve())))
        return 0.60

    def ensure(ep, **kw):
        kw.setdefault("thresholds", THR)
        kw.setdefault("fit_fn", fake_fit)
        kw.setdefault("verbose", False)
        return xs.ensure_episode_extrinsic(tmp, cam, ep, masks, **kw)

    # ---- Case 1: overlap 0.68 >= copy_thr 0.63 -> COPIED ----
    epA = _mk_episode(tmp, "epA")
    set_shared("epA", 0.68)
    e1 = ensure(epA, refit=False)
    assert e1["status"] == "copied", e1
    assert Path(e1["extrinsic"]) == xs.shared_extrinsic_path(tmp, cam), e1

    # ---- Case 2: AUTO band: 0.56 <= 0.58 < 0.63 -> FITTED via 'auto', warm-started ----
    epB = _mk_episode(tmp, "epB")
    set_shared("epB", 0.58)
    fit_log.clear()
    e2 = ensure(epB, refit=True, skip_existing=False)
    assert e2["status"] == "fitted" and e2.get("warm_start") == "finetune_pooled", e2
    # the pooled pose is a valid warm start here, so CMA-ES finetunes it (no human)
    assert fit_log == [("epB", "finetune_pooled", shared_key)], fit_log

    # ---- Case 3: too far to trust: 0.10 < gui_thr 0.56 -> ask the operator ----
    epC = _mk_episode(tmp, "epC")
    set_shared("epC", 0.10)
    fit_log.clear()
    e3 = ensure(epC, refit=True, skip_existing=False)
    assert e3["status"] == "fitted" and e3.get("warm_start") == "warmstart_gui", e3
    assert fit_log and fit_log[0][1] == "warmstart_gui", fit_log

    # ---- Case 4: no_refit + low overlap -> LOW_IOU_KEPT ----
    epD = _mk_episode(tmp, "epD")
    set_shared("epD", 0.10)
    e4 = ensure(epD, refit=False)
    assert e4["status"] == "low_iou_kept", e4

    # ---- Case 5: below the finetune band always asks the operator ----
    epE = _mk_episode(tmp, "epE")
    set_shared("epE", 0.10)
    fit_log.clear()
    e5 = ensure(epE, refit=True, skip_existing=False)
    assert e5["status"] == "fitted" and e5.get("warm_start") == "warmstart_gui", e5

    # ---- Case 6: renderer resolver: copied->shared, fitted->pool member ----
    assert xs.resolve_episode_extrinsic(tmp, cam, epA) == xs.shared_extrinsic_path(tmp, cam)
    assert xs.resolve_episode_extrinsic(tmp, cam, epB) == Path(e2["extrinsic"]).resolve()

    # ---- Case 7: cached — re-ensure epB with skip_existing -> no new fit ----
    fit_log.clear()
    e7 = ensure(epB, refit=True, skip_existing=True)
    assert e7["status"] == "cached" and not fit_log, (e7, fit_log)

    # ---- Case 8: mapping persists with relative paths; pool grew ----
    mp = xs.load_mapping(tmp, cam, THR)
    assert {"epB", "epC", "epE"} <= {m["id"] for m in mp["pool"]}, mp["pool"]
    for entry in mp["episodes"].values():
        assert not Path(entry["extrinsic"]).is_absolute(), entry

    # ---- Case 9: the gate uses a reference measured the SAME way, not fit_iou --
    # A pose whose fitter reported 0.70 but which actually MEASURES 0.50 on its
    # own episode must be judged against 0.50. Otherwise every episode of that
    # camera pose (scoring ~0.50) is refit against an unreachable 0.9*0.70=0.63.
    params = xs.eval_params(CFG)
    xs.register_pool_member(tmp, cam, member_id=xs.SHARED_ID,
                            path=xs.shared_extrinsic_path(tmp, cam),
                            source_episode="epA", fit_iou=0.70, eval_iou=0.50,
                            params=params, thresholds=THR)
    epF = _mk_episode(tmp, "epF")
    set_shared("epF", 0.46)                 # 0.9*0.50 = 0.45 -> copy
    fit_log.clear()
    e9 = ensure(epF, refit=True, skip_existing=False, eval_cfg=CFG)
    assert e9["status"] == "copied", (e9, "reference must come from eval_iou")
    assert not fit_log, fit_log
    print("  ok: gate uses the pose's measured reference, not the fitter's IoU")

    # ---- Case 10: eval settings changed -> reference re-measured on its source --
    other = xs.EvalCfg(n_select=CFG.n_select, n_points_per_link=CFG.n_points_per_link * 2,
                       device="cpu")
    set_shared("epA", 0.62)                 # what the pose measures under the new params
    def masks_for(ep_key):
        hit = tmp / ep_key / f"{ep_key}.json"
        return (hit, masks) if hit.is_file() else None
    epG = _mk_episode(tmp, "epG")
    set_shared("epG", 0.57)                 # 0.9*0.62 = 0.558 -> copy
    fit_log.clear()
    e10 = ensure(epG, refit=True, skip_existing=False, eval_cfg=other,
                 masks_for=masks_for)
    assert e10["status"] == "copied", (e10, "stale reference must be re-measured")
    assert not fit_log, fit_log
    mp = xs.load_mapping(tmp, cam, THR)
    shared_m = next(m for m in mp["pool"] if m["id"] == xs.SHARED_ID)
    assert shared_m["eval_iou"] == 0.62, shared_m
    assert shared_m["eval_params"] == xs.eval_params(other), shared_m
    print("  ok: changing the eval settings re-measures the reference, no spurious refit")

    # ---- Case 11: a fresh fit records its own measured overlap ----------------
    epH = _mk_episode(tmp, "epH")
    set_shared("epH", 0.10)                                   # far -> operator
    pool_p = str(xs.pool_member_path(tmp, cam, "epH").resolve())
    scores[("epH", pool_p)] = 0.66                            # what the new pose measures
    e11 = ensure(epH, refit=True, skip_existing=False, eval_cfg=CFG)
    mp = xs.load_mapping(tmp, cam, THR)
    m11 = next(m for m in mp["pool"] if m["id"] == "epH")
    assert m11["eval_iou"] == 0.66 and m11["eval_params"] == params, m11
    assert e11["iou"] == 0.66, e11
    print("  ok: a fresh fit stores a reference in the gate's own units")

    # ---- Case 12: evidence that a pose is better than recorded raises the bar --
    epI = _mk_episode(tmp, "epI")
    set_shared("epI", 0.80)                 # better than the recorded 0.62
    ensure(epI, refit=False, eval_cfg=other, masks_for=masks_for)
    mp = xs.load_mapping(tmp, cam, THR)
    shared_m = next(m for m in mp["pool"] if m["id"] == xs.SHARED_ID)
    assert shared_m["eval_iou"] == 0.80, shared_m
    print("  ok: a better-matching episode raises the pose's reference")

    # ---- Case 13: the mapping lock is NOT held across the fit -----------------
    # A warm-start pick blocks on a human; holding the lock through that would
    # stall every other process touching this camera.
    started, release = threading.Event(), threading.Event()

    def blocking_fit(episode_json, camera, out_path, mode, init_ext):
        _write_ext(Path(out_path), 0.60)
        started.set()
        if not release.wait(timeout=20.0):
            raise AssertionError("fit was never released")
        return 0.60

    epJ = _mk_episode(tmp, "epJ")
    set_shared("epJ", 0.10)
    t = threading.Thread(target=lambda: ensure(epJ, refit=True, skip_existing=False,
                                               fit_fn=blocking_fit, eval_cfg=CFG),
                         daemon=True)
    t.start()
    assert started.wait(timeout=20.0), "the fit never started"
    # while that fit blocks, another episode must still be assignable
    epK = _mk_episode(tmp, "epK")
    set_shared("epK", 0.80)
    done = []
    t2 = threading.Thread(target=lambda: done.append(
        ensure(epK, refit=False, eval_cfg=other, masks_for=masks_for)), daemon=True)
    t2.start(); t2.join(timeout=15.0)
    assert done and done[0]["status"] == "copied", (
        "a blocked warm-start fit held the mapping lock: another episode could "
        "not be assigned while the operator was being asked")
    release.set(); t.join(timeout=20.0)
    print("  ok: a blocking operator pick does not hold the mapping lock")

    # ---- Case 14: the mapping records what is estimated, so a resume can skip --
    # The ensure step is idempotent but it is a SUBPROCESS: ~1.8 s per pair just to
    # read the mapping and report "cached". The orchestrator consults the record
    # instead — and must stop trusting it when the gate that produced it changes.
    epA2 = _mk_episode(tmp, "epA")           # assigned as "copied" in case 1
    assert xs.episode_assigned(tmp, cam, epA2, THR), \
        "an assigned episode must be recognised from the mapping"
    other_gate = xs.Thresholds(min_iou=THR.min_iou, copy_ratio=0.95,
                               gui_ratio=THR.gui_ratio)
    assert not xs.episode_assigned(tmp, cam, epA2, other_gate), \
        "a changed gate must expire the record so the episode is decided again"
    assert not xs.episode_assigned(tmp, cam, _mk_episode(tmp, "epNever"), THR), \
        "an episode with no entry must not be reported as assigned"
    mp = xs.load_mapping(tmp, cam, THR)
    assert mp["episodes"]["epA"].get("thresholds") == xs.thresholds_dict(THR), \
        f"the gate must be stamped on the entry ({mp['episodes']['epA']})"
    # a low_iou_kept entry is NOT an assignment: it means nothing cleared the floor
    mp["episodes"]["epLow"] = {"extrinsic": mp["episodes"]["epA"]["extrinsic"],
                               "iou": 0.1, "status": "low_iou_kept",
                               "thresholds": xs.thresholds_dict(THR)}
    xs.save_mapping(tmp, cam, mp)
    assert not xs.episode_assigned(tmp, cam, _mk_episode(tmp, "epLow"), THR), \
        "low_iou_kept must not count as assigned (it has to be retried)"
    print("  ok: assignments are recorded, recognised, and expire with the gate")

    print("test_extrinsic_stream: all checks passed "
          "(copied / auto-band / gui-band / low_iou_kept / forced-auto / resolve / "
          "cached / persistence / measured reference / recalibration / unlocked fit)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
