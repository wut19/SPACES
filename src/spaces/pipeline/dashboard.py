"""Live web dashboard for the streaming orchestrator.

One page, one port. It shows the pipeline's progress **and** hosts the
human-in-the-loop step: whenever a camera needs a warm start, the request appears
here, the operator clicks correspondences, solves PnP and submits, and the
pipeline resumes. The next request replaces it automatically.

Why it exists
-------------
Extrinsic estimation has exactly one mode — a hand-picked pose refined by CMA-ES
(see :mod:`spaces.extrinsic.fit`) — so a long dataset run *will* stop and ask for
input. Previously each request spawned its own short-lived GUI on its own port,
which is unusable over an SSH tunnel and gives no view of the run. Here the
picker is **mounted inside this server** under ``/pnp/<id>/``: the whole run needs
a single forwarded port, and the operator keeps one tab open.

Blocking semantics
------------------
``fit_cei --warmstart_server <url>`` POSTs a request and then polls until it is
answered. Nothing about that is bypassable: the extrinsic stage stays blocked, and
because rendering depends on it in the DAG, every render that needs the pose waits
too. If nobody answers, the pipeline waits.

Endpoints
---------
=========================  ==================================================
``GET  /``                 dashboard page
``GET  /api/state``        run + stage progress + PnP queue (JSON, polled)
``POST /api/pnp/request``  enqueue a warm-start request (from ``fit_cei``)
``GET  /api/pnp/<id>``     status of one request (polled by ``fit_cei``)
``GET  /pnp/<id>/...``     the picker itself (``spaces.extrinsic.gui_web``)
=========================  ==================================================
"""

from __future__ import annotations

import contextlib
import json
import os
import threading
import time
import traceback
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import unquote

from spaces import layout
from pathlib import Path
from typing import Optional

__all__ = ["Dashboard", "DashboardState", "PnpRequest"]

_MAX_EVENTS = 400


# ════════════════════════════════════════════════════════════════════
# State
# ════════════════════════════════════════════════════════════════════

@dataclass
class PnpRequest:
    """One warm-start pick the pipeline is waiting on."""
    id: str
    episode_json: str
    camera: str
    output: str
    mask_root: Optional[str] = None
    joint_source: Optional[str] = None
    fallback: dict = field(default_factory=dict)
    status: str = "waiting"          # waiting | loading | ready | done | failed
    error: Optional[str] = None
    created: float = field(default_factory=time.time)
    answered: Optional[float] = None
    # ── review phase ────────────────────────────────────────────────────
    # A saved pose is only a warm start: CMA-ES refines it and the result may
    # still be wrong. The fitter posts the finished fit back here with its debug
    # overlay so the operator can watch the projection and either accept it or
    # throw it away and pick again. `phase` is what the UI switches on.
    phase: str = "pick"             # pick | review
    overlay: Optional[str] = None   # overlay.mp4 of the finished fit
    fit_stats: dict = field(default_factory=dict)
    decision: Optional[str] = None  # approve | reject (set by the operator)
    decided: Optional[float] = None
    attempt: int = 1                # how many picks this request has been through
    # lazily built picker state (spaces.extrinsic.gui_web.AppState)
    gui_state: object = None
    gui_handler: object = None
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    @property
    def init_json(self) -> Path:
        return Path(self.output) / "init_extrinsic.json"

    def public(self) -> dict:
        return {
            "id": self.id,
            "episode": Path(self.episode_json).stem,
            "episode_json": self.episode_json,
            "camera": self.camera,
            "status": self.status,
            "error": self.error,
            "waiting_s": round((self.answered or time.time()) - self.created, 1),
            "url": f"/pnp/{self.id}/",
            "init_json": str(self.init_json),
            "phase": self.phase,
            "attempt": self.attempt,
            "decision": self.decision,
            "has_overlay": bool(self.overlay and Path(self.overlay).is_file()),
            "overlay_url": f"/media/overlay/{self.id}",
            "fit_stats": dict(self.fit_stats),
        }


class DashboardState:
    """Thread-safe snapshot of the run, shared with the HTTP handler."""

    def __init__(self, run: Optional[dict] = None):
        self._lock = threading.RLock()
        self.run = dict(run or {})
        self.run.setdefault("started", time.time())
        self.stages: "OrderedDict[str, dict]" = OrderedDict()
        self.events: deque = deque(maxlen=_MAX_EVENTS)
        self.pnp: "OrderedDict[str, PnpRequest]" = OrderedDict()
        self._pnp_seq = 0
        self.finished: Optional[dict] = None
        self.episode_list: list = list(self.run.get("episode_list") or [])
        # episode -> why droid2cei could not convert it. Kept in the listing (not
        # dropped) so the matrix says FAILED instead of the row quietly vanishing.
        self.failed_episodes: dict = {}
        self.artifacts = _Artifacts(self.run)

    # ── progress ────────────────────────────────────────────────────
    def stage_event(self, stage: str, tag: str, status: str, *,
                    gpu: Optional[str] = None, seconds: Optional[float] = None,
                    log: Optional[str] = None, detail: Optional[str] = None) -> None:
        key = f"{stage}::{tag}"
        with self._lock:
            rec = self.stages.get(key) or {"stage": stage, "tag": tag,
                                           "started": time.time()}
            rec["status"] = status
            if gpu is not None:
                rec["gpu"] = gpu
            if seconds is not None:
                rec["seconds"] = round(seconds, 1)
            if log is not None:
                rec["log"] = log
            if detail is not None:
                rec["detail"] = detail
            rec["updated"] = time.time()
            self.stages[key] = rec
            self.events.append({"t": time.time(), "stage": stage, "tag": tag,
                                "status": status,
                                "text": f"{stage} {status} {tag}"
                                        + (f" ({rec['seconds']}s)" if rec.get("seconds") else "")})

    def note(self, text: str, *, stage: str = "pipeline") -> None:
        with self._lock:
            self.events.append({"t": time.time(), "stage": stage, "tag": "",
                                "status": "NOTE", "text": text})

    def set_finished(self, rc: int, summary: str = "") -> None:
        with self._lock:
            self.finished = {"rc": int(rc), "summary": summary, "at": time.time()}

    # ── PnP requests ────────────────────────────────────────────────
    def add_pnp(self, **kw) -> PnpRequest:
        with self._lock:
            self._pnp_seq += 1
            rid = f"r{self._pnp_seq:03d}"
            req = PnpRequest(id=rid, **kw)
            self.pnp[rid] = req
            self.events.append({"t": time.time(), "stage": "extrinsic",
                                "tag": f"{Path(req.episode_json).stem}[{req.camera}]",
                                "status": "NEEDS PnP",
                                "text": f"operator action required: pick a pose for "
                                        f"{req.camera}"})
            return req

    def submit_review(self, rid: str, *, overlay: Optional[str],
                      fit_stats: Optional[dict]) -> Optional[PnpRequest]:
        """A finished fit is handed back for the operator to accept or discard."""
        with self._lock:
            req = self.pnp.get(rid)
            if req is None:
                return None
            req.phase = "review"
            req.decision = None
            req.overlay = overlay
            req.fit_stats = dict(fit_stats or {})
            req.status = "done"          # the pick itself is answered
            self.events.append({"t": time.time(), "stage": "extrinsic",
                                "tag": f"{Path(req.episode_json).stem}[{req.camera}]",
                                "status": "NEEDS REVIEW",
                                "text": f"operator action required: approve the "
                                        f"{req.camera} fit or discard and re-pick"})
            return req

    def decide_review(self, rid: str, decision: str) -> Optional[PnpRequest]:
        """Record approve/reject. A reject rewinds the request to the pick phase.

        Rewinding rather than creating a new request keeps the picker that is
        already built (and the tab already open), so discarding costs the operator
        nothing but a click; ``attempt`` is what tells the page to start over.
        """
        with self._lock:
            req = self.pnp.get(rid)
            if req is None:
                return None
            if decision == "approve":
                req.decision = "approve"
                req.decided = time.time()
                req.answered = req.answered or req.decided
                req.status = "done"
                self.events.append({"t": time.time(), "stage": "extrinsic",
                                    "tag": f"{Path(req.episode_json).stem}[{req.camera}]",
                                    "status": "APPROVED",
                                    "text": f"{req.camera} fit approved — pipeline resuming"})
                return req
            # ── discard: throw the pose away and ask for another one ──
            with contextlib.suppress(Exception):
                if req.init_json.is_file():
                    req.init_json.unlink()
            st = req.gui_state
            if st is not None and hasattr(st, "saved_event"):
                with contextlib.suppress(Exception):
                    st.saved_event.clear()
            req.decision = "reject"        # the fitter reads this, then it is cleared
            req.decided = time.time()
            req.attempt += 1
            req.overlay = None
            req.fit_stats = {}
            req.answered = None
            self.events.append({"t": time.time(), "stage": "extrinsic",
                                "tag": f"{Path(req.episode_json).stem}[{req.camera}]",
                                "status": "DISCARDED",
                                "text": f"{req.camera} fit discarded — pick attempt "
                                        f"{req.attempt}"})
            return req

    def rewind_to_pick(self, rid: str) -> None:
        """Put a rejected request back in the pick phase (called by the fitter)."""
        with self._lock:
            req = self.pnp.get(rid)
            if req is None:
                return
            req.phase = "pick"
            req.decision = None
            req.status = "ready" if req.gui_handler is not None else "waiting"

    def set_failed_episodes(self, failed: dict) -> None:
        """Label episodes the conversion could not produce (excluded downstream)."""
        with self._lock:
            self.failed_episodes = dict(failed or {})
            self.artifacts.failed = dict(self.failed_episodes)
            self.artifacts.invalidate()

    def get_pnp(self, rid: str) -> Optional[PnpRequest]:
        with self._lock:
            return self.pnp.get(rid)

    def active_pnp(self) -> Optional[PnpRequest]:
        """The request the operator should be working on.

        A fit awaiting review outranks a pose still to be picked: the pipeline is
        blocked on the review of work already done, and answering it may be a
        single click.
        """
        with self._lock:
            for req in self.pnp.values():
                if req.phase == "review" and req.decision is None:
                    return req
            for req in self.pnp.values():
                if req.status in ("waiting", "loading", "ready"):
                    return req
            return None

    def snapshot(self) -> dict:
        with self._lock:
            stages = list(self.stages.values())
            active = self.active_pnp()
            by_stage: dict = {}
            for r in stages:
                b = by_stage.setdefault(r["stage"], {"running": 0, "ok": 0, "fail": 0})
                st = r.get("status", "")
                if st == "START":
                    b["running"] += 1
                elif st == "OK":
                    b["ok"] += 1
                elif st.startswith("FAIL"):
                    b["fail"] += 1
            return {
                "run": self.run,
                "now": time.time(),
                "elapsed_s": round(time.time() - float(self.run.get("started", time.time())), 1),
                "by_stage": by_stage,
                "stages": stages[-200:],
                "events": list(self.events)[-120:],
                "pnp": {
                    "active": active.public() if active else None,
                    "all": [r.public() for r in self.pnp.values()],
                    "pending": sum(1 for r in self.pnp.values()
                                   if r.status in ("waiting", "loading", "ready")
                                   or (r.phase == "review" and r.decision is None)),
                    # Finished = approved, or saved with nobody asking for a
                    # review (--no_review, or a standalone picker). A pose that
                    # is saved but still awaiting review is NOT finished.
                    "answered": sum(1 for r in self.pnp.values()
                                    if r.decision == "approve"
                                    or (r.status == "done" and r.phase == "pick")),
                },
                "finished": self.finished,
            }


# ════════════════════════════════════════════════════════════════════
# Picker construction (reuses spaces.extrinsic.gui_web in-process)
# ════════════════════════════════════════════════════════════════════

def _build_gui(req: PnpRequest) -> None:
    """Build the picker's AppState for one request (slow: loads video + meshes)."""
    import argparse

    from spaces.extrinsic import gui_web

    # The resolver reads a full argparse namespace; give it every field it may
    # touch, with the explicit-file overrides left unset (CEI mode).
    ns = argparse.Namespace(
        episode_json=req.episode_json, camera=req.camera,
        mask_root=req.mask_root, joint_source=req.joint_source,
        fallback_fx=req.fallback.get("fx"), fallback_fy=req.fallback.get("fy"),
        fallback_cx=req.fallback.get("cx"), fallback_cy=req.fallback.get("cy"),
        fallback_hfov_deg=req.fallback.get("hfov_deg") or 87.0,
        fallback_vfov_deg=req.fallback.get("vfov_deg") or 58.0,
        dataset_root=None, output=req.output,
        urdf=None, joints=None, joint_names_json=None, intrinsics=None,
        masks_dir=None, video=None, n_points_per_link=1500, device="cpu",
        shutdown_after_save=False,
    )
    resolved = gui_web._resolve_cei_inputs(ns)
    joints = gui_web._load_joints(resolved["joints"])
    joint_names = json.loads(Path(resolved["joint_names_json"]).read_text())
    intr = (gui_web.Intrinsics.from_json(resolved["intrinsics"])
            if resolved["intrinsics"] else None)
    masks = gui_web._load_masks(resolved["masks_dir"])
    frames = gui_web._load_video_frames(resolved["video"])
    n = len(joints)
    if masks is not None:
        n = min(n, len(masks))
        masks = masks[:n]
    joints = joints[:n]
    state = gui_web.AppState(
        urdf=resolved["urdf"], joints=joints, joint_names=joint_names, intr=intr,
        masks=masks, frames=frames, n_points_per_link=1500, output=req.output,
        masks_dir=resolved["masks_dir"], device="cpu",
        episode_json=req.episode_json, camera=req.camera, mask_root=req.mask_root,
        shutdown_after_save=False,
    )
    req.gui_state = state
    req.gui_handler = gui_web.make_handler(state)


# ════════════════════════════════════════════════════════════════════
# Artifact previews (deliberately zero-cost)
# ════════════════════════════════════════════════════════════════════

# Nothing here transcodes, re-encodes or spawns a process. The stages already
# write mp4s (inpainted background, robot-only render, composite) so those are
# served straight off disk with HTTP range support, and the SAM3 masks — which are
# a PNG sequence, not a video — are animated **in the browser** from a handful of
# individual PNGs. Cost to the pipeline: a few stat() calls per poll (cached) and
# a file read per request, on the dashboard's own thread.

_ARTIFACT_TTL = 4.0          # seconds; how long a directory scan is reused
_SETTLE_S = 2.5              # an mp4 must be untouched this long to count as complete


def _complete_mp4(path: Optional[Path]) -> bool:
    """True when the file exists AND is no longer being written.

    A stage writes its mp4 progressively, so "the file exists" is not the same as
    "the file is playable": handing a half-written video to the browser makes it
    stop partway or refuse to decode. Requiring the mtime to have settled is a
    cheap, dependency-free way to avoid advertising one.
    """
    if path is None:
        return False
    try:
        st = path.stat()
    except OSError:
        return False
    return st.st_size > 0 and (time.time() - st.st_mtime) > _SETTLE_S


class _Artifacts:
    """Locates per-episode preview media under the pipeline's roots."""

    def __init__(self, roots: dict):
        self.cei_root = Path(roots.get("cei_root", "")) if roots.get("cei_root") else None
        self.mask_root = Path(roots.get("mask_root", "")) if roots.get("mask_root") else None
        self.inpainted_root = (Path(roots.get("inpainted_root", ""))
                               if roots.get("inpainted_root") else None)
        self.render_root = (Path(roots.get("render_root", ""))
                            if roots.get("render_root") else None)
        self.aligned_root = (Path(roots.get("aligned_root", ""))
                             if roots.get("aligned_root") else None)
        # Per-episode extrinsics; falls back to the render root, which is the same
        # intermediate tree in every shipped configuration.
        self.extrinsic_root = (Path(roots.get("extrinsic_root", ""))
                               if roots.get("extrinsic_root") else self.render_root)
        self.target = roots.get("target") or ""
        self.failed: dict = {}
        self.cameras = list(roots.get("cameras") or [])
        self._inner: dict = {}
        self._cache: tuple = (0.0, [])
        self._maps: dict = {}   # cam -> (mtime_ns, mapping) for extrinsic_map.json
        self._lock = threading.Lock()

    # ── paths ───────────────────────────────────────────────────────
    def _ep_rel(self, ep: str) -> Path:
        inner = self._inner.get(ep)
        if inner is None:
            inner = ep
            outer = (self.cei_root / ep) if self.cei_root else None
            if outer is not None and outer.is_dir():
                subs = [s.name for s in outer.iterdir() if s.is_dir()]
                if subs:
                    inner = subs[0]
            self._inner[ep] = inner
        return Path(ep) / self._inner[ep]

    def source_mp4(self, ep: str, cam: str) -> Optional[Path]:
        if not self.cei_root:
            return None
        stem = "wrist1" if cam == "wrist" else cam
        return self.cei_root / self._ep_rel(ep) / f"{stem}.mp4"

    def mask_dir(self, ep: str, cam: str) -> Optional[Path]:
        if not self.mask_root:
            return None
        return self.mask_root / self._ep_rel(ep) / "masks" / cam / "masks"

    def inpainted_mp4(self, ep: str, cam: str) -> Optional[Path]:
        if not self.inpainted_root:
            return None
        stem = "wrist1" if cam == "wrist" else cam
        return (self.inpainted_root / self._ep_rel(ep) / "inpainted" / cam / stem
                / "inpaint_out.mp4")

    def render_dir(self, ep: str, cam: str) -> Optional[Path]:
        if not self.render_root:
            return None
        return (self.render_root / self._ep_rel(ep) / "renders"
                / f"{self.target}_{cam}")

    def robot_mp4(self, ep: str, cam: str) -> Optional[Path]:
        d = self.render_dir(ep, cam)
        return (d / "videos" / f"cei_{cam}_deform_robot.mp4") if d else None

    def composite_mp4(self, ep: str, cam: str) -> Optional[Path]:
        d = self.render_dir(ep, cam)
        return (d / "composite_over_inpainted.mp4") if d else None

    def cei_done(self, ep: str) -> bool:
        if not self.cei_root:
            return False
        rel = self._ep_rel(ep)
        return (self.cei_root / rel / f"{rel.name}.json").is_file()

    def align_done(self, ep: str) -> bool:
        """Aligned for THIS target — another target's trajectory does not count."""
        if not self.aligned_root:
            return False
        rel = self._ep_rel(ep)
        return layout.aligned_qpos(self.aligned_root, rel, rel.name,
                                   self.target).is_file()

    def extrinsic_done(self, cam: str) -> bool:
        """Is the dataset-level (seed / fallback) pose fitted?"""
        if not self.cei_root:
            return False
        return layout.shared_extrinsic_json(self.cei_root, cam).is_file()

    def episode_extrinsic(self, ep: str, cam: str) -> Optional[Path]:
        """This episode's OWN fitted pose, or None."""
        if not self.extrinsic_root:
            return None
        p = layout.extrinsic_json(self.extrinsic_root, self._ep_rel(ep), cam)
        return p if p.is_file() else None

    def extrinsic_overlay(self, ep: str, cam: str) -> Optional[Path]:
        """The overlay video for this episode's fit, or None.

        This is the artefact an unattended (``--warm_start droid``) fit is checked
        by, so the dashboard serves it beside the other per-camera previews.
        """
        if not self.extrinsic_root:
            return None
        p = layout.extrinsic_overlay_mp4(self.extrinsic_root, self._ep_rel(ep), cam)
        return p if p.is_file() else None

    def _mapping(self, cam: str) -> dict:
        """``<cam>_ext_param/extrinsic_map.json``, re-read when it changes.

        Keyed by the inner episode stem (``extrinsic_stream.episode_key``).
        """
        if not self.cei_root:
            return {}
        p = self.cei_root / f"{cam}_ext_param" / "extrinsic_map.json"
        try:
            stamp = p.stat().st_mtime_ns
        except OSError:
            return {}
        hit = self._maps.get(cam)
        if hit and hit[0] == stamp:
            return hit[1]
        try:
            mp = json.loads(p.read_text())
        except Exception:  # noqa: BLE001 - written under a lock; a torn read is transient
            return (hit[1] if hit else {})
        self._maps[cam] = (stamp, mp)
        return mp

    def extrinsic_state(self, ep: str, cam: str) -> dict:
        """What the UI needs: whose pose this episode will render with, and its IoU.

        Three distinct states, which the previous version conflated:

        * ``episode`` — this episode has its OWN fitted pose;
        * ``pooled``  — the mapping explicitly assigned it a pooled pose (a real
          decision was made for THIS episode);
        * ``None``    — not estimated yet.

        The bug being fixed: "a dataset-level extrinsic.json exists" was reported
        as ``shared`` for *every* episode. Since the seed fit creates that file
        almost immediately, all episodes showed ``shared`` from then on, so the
        column said nothing about progress and unestimated episodes looked handled.
        A fallback being *available* is not the same as this episode having been
        decided.
        """
        per_ep = self.episode_extrinsic(ep, cam)
        iou, status, src = None, None, None
        if per_ep is not None:
            src = "episode"
            try:
                blob = json.loads(per_ep.read_text())
                asg = blob.get("assigned") or {}
                status = asg.get("status")
                # THIS episode's measured overlap. fit_stats.iou_final belongs to
                # whichever episode the pose was fitted from, so for a reused
                # ("copied") pose it would overstate the quality here.
                iou = asg.get("iou")
                if iou is None:
                    iou = (blob.get("fit_stats") or {}).get("iou_final")
            except Exception:  # noqa: BLE001 - a half-written fit must not break the page
                iou, status = None, None
        else:
            rec = ((self._mapping(cam).get("episodes") or {})
                   .get(self._ep_rel(ep).name))
            if rec:
                src, status, iou = "pooled", rec.get("status"), rec.get("iou")
        return {"source": src, "iou": iou, "status": status,
                "overlay": self.extrinsic_overlay(ep, cam) is not None}

    def resolve(self, kind: str, ep: str, cam: str) -> Optional[Path]:
        fn = {"source": self.source_mp4, "inpainted": self.inpainted_mp4,
              "robot": self.robot_mp4, "composite": self.composite_mp4,
              "extrinsic_overlay": self.extrinsic_overlay}.get(kind)
        return fn(ep, cam) if fn else None

    def mask_pngs(self, ep: str, cam: str, n: int = 12) -> list:
        d = self.mask_dir(ep, cam)
        if not d or not d.is_dir():
            return []
        files = sorted(d.glob("*.png"))
        if not files:
            return []
        if len(files) <= n:
            return files
        step = len(files) / float(n)
        return [files[min(len(files) - 1, int(i * step))] for i in range(n)]

    def invalidate(self) -> None:
        """Force the next listing to be rebuilt (labels changed)."""
        with self._lock:
            self._cache = (0.0, [])

    # ── listing (cached) ────────────────────────────────────────────
    def listing(self, episodes: list) -> list:
        with self._lock:
            age = time.time() - self._cache[0]
            if age < _ARTIFACT_TTL and self._cache[1]:
                return self._cache[1]
        out = []
        for ep in episodes:
            row = {"episode": ep, "cameras": {},
                   "cei": self.cei_done(ep), "align": self.align_done(ep),
                   "failed": self.failed.get(ep)}
            for cam in self.cameras:
                md = self.mask_dir(ep, cam)
                n_masks = 0
                if md and md.is_dir():
                    # cheap: stop counting early, we only need "has masks"
                    for i, _ in enumerate(md.glob("*.png")):
                        n_masks = i + 1
                        if n_masks >= 400:
                            break
                row["cameras"][cam] = {
                    "extrinsic": self.extrinsic_state(ep, cam),
                    "extrinsic_overlay": _complete_mp4(self.extrinsic_overlay(ep, cam)),
                    "source": _complete_mp4(self.source_mp4(ep, cam)),
                    "masks": n_masks,
                    "inpainted": _complete_mp4(self.inpainted_mp4(ep, cam)),
                    "robot": _complete_mp4(self.robot_mp4(ep, cam)),
                    "composite": _complete_mp4(self.composite_mp4(ep, cam)),
                    # exists but still being written -> shown as "writing…"
                    "writing": sorted(k for k, p in (
                        ("inpainted", self.inpainted_mp4(ep, cam)),
                        ("robot", self.robot_mp4(ep, cam)),
                        ("composite", self.composite_mp4(ep, cam)))
                        if p is not None and p.is_file() and not _complete_mp4(p)),
                }
            out.append(row)
        with self._lock:
            self._cache = (time.time(), out)
        return out

    def extrinsics(self) -> dict:
        return {cam: self.extrinsic_done(cam) for cam in self.cameras}


def _serve_file_range(handler, path: Path, ctype: str) -> None:
    """Send a file, honouring a single ``Range`` request, in chunks.

    Range support is what lets the browser scrub an mp4 without downloading it,
    and chunking keeps the whole video out of memory. Both matter because this
    server shares the orchestrator's process.
    """
    try:
        size = path.stat().st_size
    except OSError:
        handler.send_response(404)
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return
    start, end = 0, size - 1
    rng = handler.headers.get("Range")
    partial = False
    if rng and rng.startswith("bytes="):
        spec = rng[len("bytes="):].split(",")[0].strip()
        a, _, b = spec.partition("-")
        try:
            if a:
                start = int(a)
                end = int(b) if b else size - 1
            elif b:                                  # suffix range
                start = max(0, size - int(b))
            partial = True
        except ValueError:
            partial = False
    start = max(0, min(start, size - 1))
    end = max(start, min(end, size - 1))
    length = end - start + 1
    handler.send_response(206 if partial else 200)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Content-Length", str(length))
    handler.send_header("Accept-Ranges", "bytes")
    if partial:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.send_header("Cache-Control", "public, max-age=30")
    handler.end_headers()
    if handler.command == "HEAD":
        return
    remaining = length
    with open(path, "rb") as fh:
        fh.seek(start)
        while remaining > 0:
            chunk = fh.read(min(262144, remaining))
            if not chunk:
                break
            try:
                handler.wfile.write(chunk)
            except (BrokenPipeError, ConnectionResetError):
                return                                # the tab moved on
            remaining -= len(chunk)


# ════════════════════════════════════════════════════════════════════
# HTTP server
# ════════════════════════════════════════════════════════════════════

class Dashboard:
    """Threaded HTTP server: progress + the mounted warm-start picker."""

    def __init__(self, state: DashboardState, host: str = "0.0.0.0",
                 port: int = 8100):
        self.state = state
        self.host = host
        self.port = int(port)
        self._httpd = None
        self._thread = None

    # ── lifecycle ───────────────────────────────────────────────────
    def start(self) -> str:
        handler = _make_handler(self.state)
        last = None
        for port in range(self.port, self.port + 20):
            try:
                self._httpd = ThreadingHTTPServer((self.host, port), handler)
                self.port = port
                break
            except OSError as exc:
                last = exc
        if self._httpd is None:
            raise RuntimeError(f"dashboard could not bind a port: {last}")
        self._thread = threading.Thread(target=self._httpd.serve_forever,
                                        daemon=True, name="spaces-dashboard")
        self._thread.start()
        threading.Thread(target=self._watch_saves, daemon=True,
                         name="spaces-dashboard-watch").start()
        return self.url

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    @property
    def url(self) -> str:
        host = "localhost" if self.host in ("0.0.0.0", "", "::") else self.host
        return f"http://{host}:{self.port}/"

    # ── background: notice saved warm starts ────────────────────────
    def _watch_saves(self) -> None:
        """Mark a request done once the picker has written init_extrinsic.json.

        The picker's own ``/save`` writes the file; watching for it keeps this
        server independent of the picker's internals and works even if the
        operator saves from a reloaded tab.
        """
        while True:
            time.sleep(0.5)
            try:
                for req in list(self.state.pnp.values()):
                    # Only "done" is terminal.  A picker that failed to LOAD (bad
                    # path, missing video) must not wedge the request forever: if
                    # the pose turns up anyway, honour it.
                    if req.status == "done":
                        continue
                    st = req.gui_state
                    saved = (st is not None and st.saved_event.is_set())
                    if saved or req.init_json.is_file():
                        req.status = "done"
                        req.answered = time.time()
                        self.state.note(
                            f"warm start received for {req.camera} "
                            f"({Path(req.episode_json).stem}) — pipeline resuming",
                            stage="extrinsic")
            except Exception:            # never let the watcher die
                pass


def _make_handler(state: DashboardState):
    class Handler(BaseHTTPRequestHandler):
        server_version = "spaces-dashboard/1.0"
        # Deliberately HTTP/1.0 (the default): the mounted picker's handler was
        # written for connection-close semantics and does not always send an
        # accurate Content-Length, which HTTP/1.1 keep-alive requires — under 1.1
        # its responses arrive truncated.

        # ── helpers ─────────────────────────────────────────────────
        def log_message(self, fmt, *args):        # quiet: the run log is the log
            pass

        def _reply(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass

        def _reply_json(self, obj, code: int = 200) -> None:
            self._reply(code, json.dumps(obj, default=str).encode(), "application/json")

        def _json_body(self) -> dict:
            try:
                n = int(self.headers.get("Content-Length") or 0)
                return json.loads(self.rfile.read(n) or b"{}") if n else {}
            except Exception:
                return {}

        def _redirect_dir(self, last: str) -> None:
            """301 to <last>/ using a RELATIVE Location.

            A path-absolute Location would escape a proxy prefix
            (https://host/proxy/8100/...), so redirect relative to the current
            directory instead — browsers resolve that correctly either way.
            """
            self.send_response(301)
            self.send_header("Location", last + "/")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _pnp_route(self):
            """(request, rewritten_path) for /pnp/<id>/... else (None, None).

            ``/pnp/<id>`` without the trailing slash is redirected: the picker
            page fetches relative urls ('./meta'), which would otherwise resolve
            against /pnp/ and 404.
            """
            if not self.path.startswith("/pnp/"):
                return None, None
            rest = self.path[len("/pnp/"):]
            rid, _, tail = rest.partition("/")
            req = state.get_pnp(rid.split("?")[0])
            if req is None:
                return None, None
            return req, "/" + tail

        def _pnp_needs_slash(self, path: str) -> Optional[str]:
            """The request id when the url is /pnp/<id> with no trailing slash."""
            if not path.startswith("/pnp/"):
                return None
            rid = path[len("/pnp/"):]
            if not rid or "/" in rid:
                return None
            return rid if state.get_pnp(rid) is not None else None

        # ── GET ─────────────────────────────────────────────────────
        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                return self._reply(200, _PAGE.encode(), "text/html; charset=utf-8")
            if path == "/api/state":
                return self._reply_json(state.snapshot())
            if path == "/api/artifacts":
                return self._reply_json({
                    "target": state.artifacts.target,
                    "cameras": state.artifacts.cameras,
                    "extrinsics": state.artifacts.extrinsics(),
                    "episodes": state.artifacts.listing(state.episode_list)})
            if path.startswith("/media/overlay/"):
                return self._serve_overlay(path)
            if path.startswith("/media/"):
                return self._serve_media(path)
            if path.startswith("/mask/"):
                return self._serve_mask(path)
            if path.startswith("/api/pnp/"):
                rid = path[len("/api/pnp/"):].strip("/")
                req = state.get_pnp(rid)
                if req is None:
                    return self._reply_json({"error": "unknown request"}, 404)
                return self._reply_json(req.public())

            rid = self._pnp_needs_slash(path)
            if rid is not None:
                return self._redirect_dir(rid)
            req, sub = self._pnp_route()
            if req is not None:
                return self._serve_picker(req, sub)
            return self._reply_json({"error": "not found", "path": self.path}, 404)

        # ── POST ────────────────────────────────────────────────────
        def do_POST(self):
            path = self.path.split("?")[0]
            if path.startswith("/api/pnp/") and path.endswith("/review"):
                rid = path[len("/api/pnp/"):-len("/review")].strip("/")
                body = self._json_body()
                req = state.submit_review(rid, overlay=body.get("overlay"),
                                          fit_stats=body.get("fit_stats"))
                if req is None:
                    return self._reply_json({"error": f"no such request {rid}"}, 404)
                return self._reply_json(req.public(), 200)

            if path.startswith("/api/pnp/") and path.endswith("/rewind"):
                rid = path[len("/api/pnp/"):-len("/rewind")].strip("/")
                req = state.get_pnp(rid)
                if req is None:
                    return self._reply_json({"error": f"no such request {rid}"}, 404)
                state.rewind_to_pick(rid)
                return self._reply_json(req.public(), 200)

            if path.startswith("/api/pnp/") and path.endswith("/decide"):
                rid = path[len("/api/pnp/"):-len("/decide")].strip("/")
                body = self._json_body()
                decision = str(body.get("decision") or "").lower()
                if decision not in ("approve", "reject"):
                    return self._reply_json({"error": "decision must be approve|reject"}, 400)
                req = state.decide_review(rid, decision)
                if req is None:
                    return self._reply_json({"error": f"no such request {rid}"}, 404)
                return self._reply_json(req.public(), 200)

            if path == "/api/pnp/request":
                n = int(self.headers.get("Content-Length") or 0)
                try:
                    body = json.loads(self.rfile.read(n) or b"{}")
                except Exception as exc:
                    return self._reply_json({"error": f"bad body: {exc}"}, 400)
                missing = [k for k in ("episode_json", "camera", "output")
                           if not body.get(k)]
                if missing:
                    return self._reply_json({"error": f"missing {missing}"}, 400)
                req = state.add_pnp(
                    episode_json=str(body["episode_json"]),
                    camera=str(body["camera"]),
                    output=str(body["output"]),
                    mask_root=body.get("mask_root"),
                    joint_source=body.get("joint_source"),
                    fallback=body.get("fallback") or {},
                )
                # Pre-build the picker in the background so the tab is ready the
                # moment the operator looks at it.
                threading.Thread(target=self._prepare, args=(req,), daemon=True).start()
                return self._reply_json(req.public(), 201)

            req, sub = self._pnp_route()
            if req is not None:
                return self._serve_picker(req, sub)
            return self._reply_json({"error": "not found", "path": self.path}, 404)

        # ── preview media (served straight off disk) ────────────────
        def _serve_media(self, path: str):
            # /media/<kind>/<episode>/<camera>
            # The client escapes the episode id (encodeURIComponent), so decode
            # before matching it against the names on disk.
            parts = [unquote(p) for p in path[len("/media/"):].split("/") if p]
            if len(parts) != 3:
                return self._reply_json({"error": "usage /media/<kind>/<ep>/<cam>"}, 400)
            kind, ep, cam = parts
            f = state.artifacts.resolve(kind, ep, cam)
            if f is None or not Path(f).is_file():
                return self._reply(404, b"not produced yet", "text/plain")
            return _serve_file_range(self, Path(f), "video/mp4")

        def _serve_overlay(self, path: str):
            """The finished fit's debug overlay, for the review panel."""
            rid = unquote(path[len("/media/overlay/"):]).strip("/")
            req = state.get_pnp(rid)
            if req is None or not req.overlay:
                return self._reply(404, b"no overlay for this request", "text/plain")
            f = Path(req.overlay)
            if not f.is_file():
                return self._reply(404, b"overlay not written yet", "text/plain")
            return _serve_file_range(self, f, "video/mp4")

        def _serve_mask(self, path: str):
            # /mask/<episode>/<camera>/<i>  — one PNG of the sampled strip
            parts = [unquote(p) for p in path[len("/mask/"):].split("/") if p]
            if len(parts) != 3:
                return self._reply_json({"error": "usage /mask/<ep>/<cam>/<i>"}, 400)
            ep, cam, idx = parts
            files = state.artifacts.mask_pngs(ep, cam)
            try:
                f = files[int(idx)]
            except (ValueError, IndexError):
                return self._reply(404, b"no such mask", "text/plain")
            return _serve_file_range(self, Path(f), "image/png")

        def do_HEAD(self):
            path = self.path.split("?")[0]
            if path.startswith("/media/"):
                return self._serve_media(path)
            return self._reply(200, b"", "text/plain")

        # ── the mounted picker ──────────────────────────────────────
        def _prepare(self, req: PnpRequest) -> None:
            if req.gui_handler is not None or req.status in ("done", "failed"):
                return
            with req._lock:
                if req.gui_handler is not None:
                    return
                req.status = "loading"
                try:
                    _build_gui(req)
                    req.status = "ready"
                except Exception as exc:
                    req.status = "failed"
                    req.error = f"{type(exc).__name__}: {exc}"
                    state.note(f"picker failed to load for {req.camera}: {req.error}",
                               stage="extrinsic")
                    # The message is already on the page and in the requester's
                    # error; print the trace only when debugging.
                    if os.environ.get("SPACES_DASHBOARD_DEBUG"):
                        traceback.print_exc()

        def _serve_picker(self, req: PnpRequest, sub: str):
            if req.gui_handler is None:
                self._prepare(req)
            if req.status == "failed":
                return self._reply_json({"error": req.error or "picker failed"}, 500)
            if req.gui_handler is None:
                return self._reply(503, b"picker still loading", "text/plain")
            # The dashboard serves its OWN picker front-end (laid out to fit this
            # panel); only the data endpoints below are the picker module's.
            if self.command == "GET" and sub in ("/", "/index.html"):
                return self._reply(200, _PICKER_PAGE.encode(),
                                   "text/html; charset=utf-8")
            # Delegate to gui_web's handler: it only uses the standard
            # BaseHTTPRequestHandler API plus its own closed-over state, and its
            # page fetches RELATIVE urls ('./meta'), which resolve under this
            # prefix — so no rewriting is needed beyond stripping it.
            original = self.path
            query = ""
            if "?" in original:
                query = "?" + original.split("?", 1)[1]
            self.path = (sub or "/") + query
            # The picker's methods call ITS OWN helpers (``self._send`` with a
            # different signature, etc.). Calling them with this instance would
            # silently resolve those to the dashboard's helpers — which is how a
            # content-type string ended up as the response body. Bind the
            # picker's helpers onto this instance for the call instead.
            bound = []
            for name, fn in vars(req.gui_handler).items():
                if name.startswith("do_") or name.startswith("__") or not callable(fn):
                    continue
                bound.append(name)
                setattr(self, name, fn.__get__(self, type(self)))
            try:
                if self.command == "POST":
                    return req.gui_handler.do_POST(self)
                return req.gui_handler.do_GET(self)
            finally:
                self.path = original
                for name in bound:
                    with contextlib.suppress(AttributeError):
                        delattr(self, name)

    return Handler


_PICKER_PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>PnP warm start</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{--bg:#04060d;--line:rgba(80,220,255,.16);--cyan:#22d3ee;--mag:#e879f9;
  --lime:#a3e635;--amber:#fbbf24;--red:#fb7185;--txt:#c9d8e8;--dim:#5f7391}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--txt);overflow:hidden;
  font:12px/1.45 ui-monospace,'JetBrains Mono','SF Mono',Menlo,monospace}
#app{height:100%;display:grid;grid-template-rows:auto auto 1fr auto;gap:7px;padding:8px}
/* toolbar */
.bar{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.bar .sp{flex:1}
button{background:rgba(12,18,32,.9);color:var(--txt);border:1px solid var(--line);
  border-radius:6px;padding:4px 10px;font:inherit;cursor:pointer;white-space:nowrap}
button:hover:not(:disabled){border-color:var(--cyan);color:#fff;
  box-shadow:0 0 14px -4px var(--cyan)}
button:disabled{opacity:.35;cursor:default}
button.go{border-color:rgba(34,211,238,.55);color:#fff}
button.save{border-color:rgba(163,230,53,.5);color:#eaffd0}
button.save:hover:not(:disabled){box-shadow:0 0 16px -4px var(--lime)}
.grp{display:flex;align-items:center;gap:6px;border:1px solid var(--line);
  border-radius:6px;padding:3px 8px;background:rgba(12,18,32,.5)}
.grp label{color:var(--dim)}
input[type=range]{width:120px;accent-color:var(--cyan);vertical-align:middle}
.count{color:#fff;font-weight:600}
.count.lo{color:var(--amber)}
/* chips */
#chips{display:flex;gap:5px;overflow-x:auto;min-height:24px;padding-bottom:2px}
.chip{display:flex;align-items:center;gap:5px;border:1px solid var(--line);border-radius:999px;
  padding:2px 8px;background:rgba(34,211,238,.06);white-space:nowrap;cursor:pointer;
  font-size:11px}
.chip:hover{border-color:var(--mag);color:#fff}
.chip b{color:var(--cyan)}
.chip s{text-decoration:none;color:var(--dim)}
.chip.hot{border-color:var(--mag);box-shadow:0 0 12px -3px var(--mag)}
#chips .none{color:var(--dim);font-size:11px;align-self:center}
/* panes */
#panes{display:grid;grid-template-columns:1fr 1fr;gap:7px;min-height:0}
.pane{position:relative;border:1px solid var(--line);border-radius:9px;overflow:hidden;
  background:#02040a;display:flex;flex-direction:column;min-height:0;min-width:0}
.pane>h3{margin:0;padding:5px 9px;font-size:10.5px;letter-spacing:.14em;color:var(--dim);
  text-transform:uppercase;border-bottom:1px solid var(--line);display:flex;gap:8px}
.pane>h3 b{color:var(--cyan);font-weight:600}
.pane>h3 .sp{flex:1}
.pane.armed{border-color:rgba(232,121,249,.6);box-shadow:0 0 26px -12px var(--mag)}
.pane.armed>h3{color:var(--mag)}
#glwrap,#imgbox{position:relative;flex:1;min-height:0}
#gl3d{display:block;width:100%;height:100%}
#photo,#preview,#ovl{position:absolute}
#photo,#preview{object-fit:contain}
#preview{display:none}
#ovl{cursor:crosshair}
/* status */
#status{border:1px solid var(--line);border-radius:7px;padding:5px 9px;
  background:rgba(12,18,32,.6);white-space:pre-wrap;min-height:26px}
#status.ok{border-color:rgba(163,230,53,.45);color:#eaffd0}
#status.warn{border-color:rgba(251,191,36,.45);color:#ffeec2}
#status.err{border-color:rgba(251,113,133,.5);color:#ffd9df}
.metric{color:#fff}
.metric b{color:var(--lime)}
kbd{border:1px solid var(--line);border-radius:4px;padding:0 4px;color:var(--cyan);font-size:10px}
.fatal{padding:26px;text-align:center;color:var(--red);line-height:1.7}
</style></head><body>
<div id="app">
  <div class="bar">
    <div class="grp"><label>frame</label>
      <button id="fprev" title="previous frame">◀</button>
      <input id="frame" type="range" min="0" max="0" value="0" step="1">
      <button id="fnext" title="next frame">▶</button>
      <span id="fnum" class="count">0</span></div>
    <div class="grp"><label>pairs</label><span id="ncorr" class="count lo">0</span>
      <span style="color:var(--dim)">/ 4 min</span></div>
    <button id="undo" title="undo last pick (u)">undo</button>
    <button id="clear" title="clear all picks (c)">clear</button>
    <div class="sp"></div>
    <div class="grp"><label>overlay</label><input type="checkbox" id="prevon"></div>
    <div class="grp"><label>mesh</label><input id="mopa" type="range" min="0.15" max="1"
      value="0.9" step="0.05" style="width:70px"></div>
    <button id="solve" class="go" disabled title="solve PnP (enter)">solve PnP</button>
    <button id="save" class="save" disabled title="save warm start (s)">save warm start</button>
  </div>
  <div id="chips"><span class="none">no correspondences yet — click the robot, then the same
    spot in the photo</span></div>
  <div id="panes">
    <div class="pane" id="pane3d"><h3><b>1</b> click a feature on the robot
      <span class="sp"></span><span style="color:var(--dim)">drag orbit · wheel zoom</span></h3>
      <div id="glwrap"><canvas id="gl3d"></canvas></div></div>
    <div class="pane" id="paneimg"><h3><b>2</b> click the same feature in the photo
      <span class="sp"></span><span id="imgnote" style="color:var(--dim)">–</span></h3>
      <div id="imgbox"><img id="photo"><img id="preview"><canvas id="ovl"></canvas></div></div>
  </div>
  <div id="status">loading meshes…</div>
</div>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/three@0.128.0/examples/js/controls/OrbitControls.js"></script>
<script>
const $=i=>document.getElementById(i);
let meta,renderer,scene,camera,controls,raycaster,armGroup,armMat,linkMeshes={};
let corr=[],pending=null,lastT=null,hot=-1;
const photo=$('photo'),preview=$('preview'),ovl=$('ovl'),octx=ovl.getContext('2d');

function say(msg,cls){const s=$('status');s.className=cls||'';s.innerHTML=msg;}

async function init(){
  if(typeof THREE==='undefined'){
    document.body.innerHTML='<div class="fatal">three.js could not be loaded.<br>'+
      'The picker needs it from a CDN — this machine appears to be offline.<br>'+
      'Tunnel a browser that has internet access, or vendor three.min.js.</div>';
    return;
  }
  meta=await (await fetch('./meta')).json();
  $('frame').max=meta.n_frames-1;
  $('imgnote').textContent=meta.w+'×'+meta.h+(meta.has_masks?' · mask available':'');
  const cv=$('gl3d');
  renderer=new THREE.WebGLRenderer({canvas:cv,antialias:true});
  renderer.setClearColor(0x02040a,1);
  scene=new THREE.Scene();
  camera=new THREE.PerspectiveCamera(50,1,0.01,100);
  camera.up.set(0,0,1);
  camera.position.set(...meta.init_cam_pos);
  scene.add(camera);
  controls=new THREE.OrbitControls(camera,renderer.domElement);
  controls.target.set(...meta.centroid); controls.update();
  scene.add(new THREE.AmbientLight(0xffffff,.85));
  const dl=new THREE.DirectionalLight(0xffffff,.55); dl.position.set(1,1,2); scene.add(dl);
  camera.add(new THREE.DirectionalLight(0xffffff,.45));
  scene.add(new THREE.AxesHelper(meta.extent*0.35));
  raycaster=new THREE.Raycaster();
  armMat=new THREE.MeshPhongMaterial({color:0x7fb2ff,transparent:true,opacity:.9,
    side:THREE.DoubleSide,shininess:24});
  armGroup=new THREE.Group(); scene.add(armGroup);
  await buildMeshes();
  await loadFrame(0);
  wire(); layout(); animate();
  say('click a feature on the robot, then the same feature in the photo. '+
      '<kbd>u</kbd> undo · <kbd>c</kbd> clear · <kbd>enter</kbd> solve · <kbd>s</kbd> save');
}

async function buildMeshes(){
  const idx=await (await fetch('./mesh_index')).json();
  for(const L of idx.links){
    const vb=await (await fetch('./mesh_verts/'+L.name)).arrayBuffer();
    const fb=await (await fetch('./mesh_faces/'+L.name)).arrayBuffer();
    const g=new THREE.BufferGeometry();
    g.setAttribute('position',new THREE.BufferAttribute(new Float32Array(vb),3));
    g.setIndex(new THREE.BufferAttribute(new Uint32Array(fb),1));
    g.computeVertexNormals();
    const m=new THREE.Mesh(g,armMat); m.matrixAutoUpdate=false; m.visible=false;
    armGroup.add(m); linkMeshes[L.name]=m;
  }
}

async function loadFrame(i){
  photo.src='./frame/'+i+'.jpg?'+Date.now();
  const tf=await (await fetch('./transforms/'+i)).json();
  for(const n in linkMeshes){
    const T=tf[n],m=linkMeshes[n];
    if(!T){m.visible=false;continue;}
    m.matrix.set(T[0][0],T[0][1],T[0][2],T[0][3],T[1][0],T[1][1],T[1][2],T[1][3],
                 T[2][0],T[2][1],T[2][2],T[2][3],T[3][0],T[3][1],T[3][2],T[3][3]);
    m.visible=true;
  }
  clearCorr(true);                      // picks belong to one frame
  lastT=null; preview.style.display='none'; $('prevon').checked=false;
  $('save').disabled=true; $('fnum').textContent=i;
}

function sphere(p,c){
  const s=new THREE.Mesh(new THREE.SphereGeometry(meta.extent*0.013,14,14),
                         new THREE.MeshBasicMaterial({color:c}));
  s.position.set(p[0],p[1],p[2]); scene.add(s); return s;
}

function pick3d(e){
  if(e.button!==0) return;
  const r=renderer.domElement.getBoundingClientRect();
  raycaster.setFromCamera({x:((e.clientX-r.left)/r.width)*2-1,
                           y:-((e.clientY-r.top)/r.height)*2+1},camera);
  const hits=raycaster.intersectObjects(armGroup.children,false);
  if(!hits.length){say('no mesh under the cursor — orbit and click on the robot','warn');return;}
  if(pending) scene.remove(pending.s);
  const p=[hits[0].point.x,hits[0].point.y,hits[0].point.z];
  pending={p3:p,s:sphere(p,0xe879f9)};
  $('paneimg').classList.add('armed'); $('pane3d').classList.remove('armed');
  say('3D point set — now click the <b>same</b> feature in the photo →');
}

function pick2d(e){
  const r=ovl.getBoundingClientRect();
  const u=((e.clientX-r.left)/r.width)*meta.w, v=((e.clientY-r.top)/r.height)*meta.h;
  if(!pending){say('pick a point on the robot first (left pane)','warn');
    $('pane3d').classList.add('armed');return;}
  pending.s.material.color.set(0x22d3ee);
  corr.push({p3:pending.p3,p2:[u,v],s:pending.s}); pending=null;
  $('paneimg').classList.remove('armed');
  refresh(); draw();
  say(corr.length<4?`${corr.length} of 4 minimum pairs — keep going`
                   :'enough pairs — <kbd>enter</kbd> to solve PnP');
}

function refresh(){
  const n=corr.length;
  $('ncorr').textContent=n; $('ncorr').className='count'+(n<4?' lo':'');
  $('solve').disabled=n<4;
  $('chips').innerHTML = n? corr.map((c,i)=>
      `<span class="chip${i===hot?' hot':''}" data-i="${i}" title="click to remove">`
      +`<b>${i+1}</b> <s>${c.p2[0].toFixed(0)},${c.p2[1].toFixed(0)}</s> ✕</span>`).join('')
    : '<span class="none">no correspondences yet — click the robot, then the same spot in the photo</span>';
}

function draw(){
  octx.clearRect(0,0,ovl.width,ovl.height);
  const sx=ovl.width/meta.w, sy=ovl.height/meta.h;
  octx.font='600 13px ui-monospace,monospace'; octx.lineWidth=2;
  corr.forEach((c,i)=>{
    const x=c.p2[0]*sx,y=c.p2[1]*sy, on=(i===hot);
    octx.strokeStyle=on?'#e879f9':'#22d3ee'; octx.fillStyle=octx.strokeStyle;
    octx.beginPath(); octx.arc(x,y,on?8:6,0,7); octx.stroke();
    octx.beginPath(); octx.arc(x,y,1.6,0,7); octx.fill();
    octx.fillText(String(i+1),x+9,y-7);
  });
  if(pending){/* nothing to draw yet: the 2D half is missing */}
}

function undo(){
  if(pending){scene.remove(pending.s);pending=null;$('paneimg').classList.remove('armed');}
  else if(corr.length){scene.remove(corr.pop().s);}
  refresh(); draw();
}
function clearCorr(quiet){
  corr.forEach(c=>scene.remove(c.s)); corr=[];
  if(pending){scene.remove(pending.s);pending=null;}
  $('paneimg').classList.remove('armed'); hot=-1;
  refresh(); draw();
  if(!quiet) say('cleared');
}
function removeAt(i){
  if(i<0||i>=corr.length) return;
  scene.remove(corr[i].s); corr.splice(i,1); hot=-1; refresh(); draw();
}

async function solve(){
  if(corr.length<4){say('need at least 4 pairs','warn');return;}
  const f=parseInt($('frame').value);
  say('solving PnP…');
  let j;
  try{
    j=await (await fetch('./solve_pnp',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({points3d:corr.map(c=>c.p3),points2d:corr.map(c=>c.p2),frame:f})})).json();
  }catch(e){say('solve request failed: '+e,'err');return;}
  if(j.error){say('PnP failed: '+j.error,'err');return;}
  lastT=j.T;
  preview.src='./pnp_preview.jpg?'+Date.now();
  preview.style.display='block'; $('prevon').checked=true; $('save').disabled=false;
  const fi=j.frame_iou==null?'n/a':j.frame_iou.toFixed(3);
  const mi=j.mean_iou==null?'n/a':j.mean_iou.toFixed(3);
  say(`<span class="metric">solved · reprojection <b>${j.reproj_px.toFixed(1)} px</b>`
     +` · IoU this frame <b>${fi}</b> · mean <b>${mi}</b></span><br>`
     +'red = projected URDF, green = uncovered mask. Add pairs to improve, or '
     +'<kbd>s</kbd> to save.','ok');
}

async function save(){
  if(!lastT){say('solve PnP first','warn');return;}
  say('saving…');
  try{
    const j=await (await fetch('./save',{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({T:lastT,frame:parseInt($('frame').value)})})).json();
    if(j.error){say('save failed: '+j.error,'err');return;}
    say(`<span class="metric">SAVED — the pipeline is resuming.</span><br>`
       +`frame IoU <b>${(j.frame_iou||0).toFixed(3)}</b> · mean IoU `
       +`<b>${(j.mean_iou||0).toFixed(3)}</b> → ${j.output_dir}`,'ok');
    $('save').disabled=true;
  }catch(e){say('save request failed: '+e,'err');}
}

function wire(){
  renderer.domElement.addEventListener('pointerdown',e=>{
    renderer.domElement._dx=e.clientX; renderer.domElement._dy=e.clientY;});
  renderer.domElement.addEventListener('pointerup',e=>{
    const d=Math.hypot(e.clientX-renderer.domElement._dx,e.clientY-renderer.domElement._dy);
    if(d<4) pick3d(e);          // a drag is an orbit, a tap is a pick
  });
  ovl.addEventListener('click',pick2d);
  $('undo').onclick=undo; $('clear').onclick=()=>clearCorr(false);
  $('solve').onclick=solve; $('save').onclick=save;
  $('frame').oninput=e=>{$('fnum').textContent=e.target.value;};
  $('frame').onchange=e=>loadFrame(parseInt(e.target.value));
  $('fprev').onclick=()=>{const f=$('frame');f.value=Math.max(0,+f.value-1);loadFrame(+f.value);};
  $('fnext').onclick=()=>{const f=$('frame');f.value=Math.min(+f.max,+f.value+1);loadFrame(+f.value);};
  $('prevon').onchange=e=>{preview.style.display=e.target.checked&&lastT?'block':'none';};
  $('mopa').oninput=e=>{armMat.opacity=+e.target.value;};
  $('chips').onclick=e=>{const c=e.target.closest('.chip'); if(c) removeAt(+c.dataset.i);};
  $('chips').onmouseover=e=>{const c=e.target.closest('.chip');
    if(c){hot=+c.dataset.i; corr[hot].s.material.color.set(0xe879f9); refresh(); draw();}};
  $('chips').onmouseout=()=>{if(hot>=0&&corr[hot])corr[hot].s.material.color.set(0x22d3ee);
    hot=-1; refresh(); draw();};
  addEventListener('keydown',e=>{
    if(e.target.tagName==='INPUT') return;
    if(e.key==='u') undo();
    else if(e.key==='c') clearCorr(false);
    else if(e.key==='Enter'&&!$('solve').disabled) solve();
    else if(e.key==='s'&&!$('save').disabled) save();
  });
  new ResizeObserver(layout).observe($('panes'));
  addEventListener('resize',layout);
}

function layout(){
  if(!renderer) return;
  const cv=renderer.domElement, w=cv.clientWidth, h=cv.clientHeight;
  if(w&&h){renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();}
  const box=$('imgbox'), bw=box.clientWidth, bh=box.clientHeight, ar=meta.w/meta.h;
  let dw=bw,dh=bh; if(bw/bh>ar){dw=bh*ar;} else {dh=bw/ar;}
  const l=(bw-dw)/2,t=(bh-dh)/2;
  for(const el of [photo,preview,ovl]){
    el.style.left=l+'px';el.style.top=t+'px';el.style.width=dw+'px';el.style.height=dh+'px';}
  ovl.width=Math.max(1,Math.round(dw)); ovl.height=Math.max(1,Math.round(dh));
  draw();
}
function animate(){requestAnimationFrame(animate);controls.update();renderer.render(scene,camera);}
init();
</script></body></html>
"""


# ════════════════════════════════════════════════════════════════════
# The page
# ════════════════════════════════════════════════════════════════════

_PAGE = r"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><title>SPACES · pipeline control</title>
<meta name="viewport" content="width=device-width,initial-scale=1">
<style>
:root{
  --bg:#04060d; --panel:rgba(12,18,32,.72); --line:rgba(80,220,255,.14);
  --cyan:#22d3ee; --mag:#e879f9; --lime:#a3e635; --amber:#fbbf24; --red:#fb7185;
  --txt:#c9d8e8; --dim:#5f7391;
}
*{box-sizing:border-box}
html,body{height:100%}
body{margin:0;background:var(--bg);color:var(--txt);
  font:13px/1.5 ui-monospace,'JetBrains Mono','SF Mono',Menlo,monospace;
  overflow:hidden}
/* animated grid + scan */
body::before{content:'';position:fixed;inset:-50%;z-index:0;pointer-events:none;
  background-image:linear-gradient(rgba(34,211,238,.055) 1px,transparent 1px),
                   linear-gradient(90deg,rgba(34,211,238,.055) 1px,transparent 1px);
  background-size:44px 44px;animation:drift 24s linear infinite}
@keyframes drift{to{transform:translate(44px,44px)}}
body::after{content:'';position:fixed;left:0;right:0;height:140px;z-index:1;
  pointer-events:none;background:linear-gradient(180deg,transparent,rgba(34,211,238,.05),transparent);
  animation:scan 7s linear infinite}
@keyframes scan{0%{top:-140px}100%{top:100%}}
.wrap{position:relative;z-index:2;height:100%;display:flex;flex-direction:column}
header{display:flex;align-items:center;gap:18px;padding:10px 18px;
  border-bottom:1px solid var(--line);background:rgba(4,8,16,.85);backdrop-filter:blur(8px)}
.logo{font-weight:700;letter-spacing:.24em;color:#fff;text-shadow:0 0 14px var(--cyan)}
.logo b{color:var(--cyan)}
.chip{border:1px solid var(--line);border-radius:999px;padding:3px 11px;color:var(--dim);
  background:rgba(34,211,238,.05)}
.chip s{color:var(--cyan);text-decoration:none}
.grow{flex:1}
.dot{width:8px;height:8px;border-radius:50%;display:inline-block;margin-right:6px;
  background:var(--lime);box-shadow:0 0 10px var(--lime);animation:pulse 1.8s ease-in-out infinite}
@keyframes pulse{50%{opacity:.35}}
main{flex:1;display:grid;grid-template-columns:minmax(340px,26%) 1fr;gap:14px;
  padding:14px;min-height:0}
.col{display:flex;flex-direction:column;gap:14px;min-height:0}
.card{border:1px solid var(--line);border-radius:12px;background:var(--panel);
  backdrop-filter:blur(10px);display:flex;flex-direction:column;min-height:0;
  box-shadow:0 0 0 1px rgba(0,0,0,.4),0 18px 50px -30px rgba(34,211,238,.5)}
.card>h2{margin:0;padding:9px 13px;font-size:11px;letter-spacing:.18em;color:var(--dim);
  text-transform:uppercase;border-bottom:1px solid var(--line);display:flex;gap:10px;align-items:center}
.card>h2 .grow{flex:1}
.body{padding:11px 13px;overflow:auto;min-height:0}
.body.pad0{padding:0}
table{width:100%;border-collapse:collapse}
td,th{padding:3px 6px;text-align:left;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
th{color:var(--dim);font-weight:400;font-size:11px;letter-spacing:.1em}
tr+tr td{border-top:1px solid rgba(80,220,255,.07)}
.pill{display:inline-block;padding:1px 8px;border-radius:999px;font-size:11px;
  border:1px solid currentColor}
.s-START{color:var(--cyan);animation:pulse 1.4s ease-in-out infinite}
.s-OK{color:var(--lime)} .s-FAIL{color:var(--red)} .s-NOTE{color:var(--dim)}
.s-NEEDS{color:var(--amber);animation:pulse 1s ease-in-out infinite}
.bar{height:5px;border-radius:3px;background:rgba(255,255,255,.06);overflow:hidden}
.bar i{display:block;height:100%;background:linear-gradient(90deg,var(--cyan),var(--mag));
  box-shadow:0 0 12px var(--cyan)}
.stat{display:flex;justify-content:space-between;gap:10px;padding:4px 0}
.stat b{color:#fff;font-weight:600}
#log{font-size:12px}
#log div{padding:1px 0;color:var(--dim)}
#log div b{color:var(--txt);font-weight:400}
/* PnP station */
#pnpcard{flex:1}
#pnpwrap{flex:1;min-height:0;position:relative}
#pnpframe{width:100%;height:100%;border:0;background:#05070d}
#pnpreview{position:absolute;inset:0;display:flex;flex-direction:column;gap:8px;
  padding:10px;background:#05070d}
#revhead{display:flex;align-items:center;gap:10px;font:11px/1.5 var(--mono);
  color:var(--dim);flex:0 0 auto}
#revhead .hint{font-size:10px}
#revstats{color:var(--fg);letter-spacing:.04em}
#revvid{flex:1 1 auto;min-height:0;width:100%;object-fit:contain;background:#000;
  border:1px solid var(--line);border-radius:6px}
#revbtns{flex:0 0 auto;display:flex;gap:10px}
.big-btn{flex:1;padding:11px 14px;border-radius:6px;cursor:pointer;
  font:600 13px/1 var(--mono);letter-spacing:.06em;border:1px solid;
  background:transparent;transition:background .12s,box-shadow .12s}
.big-btn.ok{color:#39d98a;border-color:#39d98a}
.big-btn.ok:hover{background:rgba(57,217,138,.14);box-shadow:0 0 14px rgba(57,217,138,.25)}
.big-btn.no{color:#ff5d5d;border-color:#ff5d5d}
.big-btn.no:hover{background:rgba(255,93,93,.14);box-shadow:0 0 14px rgba(255,93,93,.25)}
.big-btn:disabled{opacity:.45;cursor:progress}
.overlay{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;
  justify-content:center;gap:14px;text-align:center;padding:30px;color:var(--dim)}
.ring{width:52px;height:52px;border-radius:50%;border:2px solid rgba(34,211,238,.2);
  border-top-color:var(--cyan);animation:spin 1s linear infinite}
@keyframes spin{to{transform:rotate(360deg)}}
.idle h3{color:var(--txt);margin:0;font-weight:500;letter-spacing:.06em}
.alert{border-color:rgba(251,191,36,.55) !important;
  box-shadow:0 0 0 1px rgba(251,191,36,.25),0 0 60px -20px rgba(251,191,36,.55) !important}
.alert>h2{color:var(--amber)}
.big{font-size:15px;color:var(--amber);letter-spacing:.1em}
kbd{border:1px solid var(--line);border-radius:4px;padding:1px 5px;color:var(--cyan)}
.done{color:var(--lime)}
/* previews */
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:10px}
.tile{border:1px solid var(--line);border-radius:9px;overflow:hidden;background:#05070d;
  position:relative}
.tile h4{margin:0;padding:5px 8px;font-size:10.5px;letter-spacing:.14em;color:var(--dim);
  text-transform:uppercase;border-bottom:1px solid var(--line);display:flex;gap:6px}
.tile h4 s{margin-left:auto;text-decoration:none;color:var(--cyan)}
.tile .slot{display:block}
.tile .m{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#02040a}
.tile .none{display:flex;align-items:center;justify-content:center;aspect-ratio:4/3;
  color:#3d4c63;font-size:11px;text-align:center;padding:8px}
select,button.mini{background:rgba(12,18,32,.9);color:var(--txt);border:1px solid var(--line);
  border-radius:6px;padding:3px 8px;font:inherit;font-size:12px}
select:focus{outline:1px solid var(--cyan)}
button.mini{cursor:pointer}
button.mini:hover{border-color:var(--cyan);color:#fff}
.ready{color:var(--lime)} .missing{color:#3d4c63}
.wr{color:var(--amber)}
/* resume matrix */
#mtx{width:100%;border-collapse:separate;border-spacing:0 3px;font-size:11px}
#mtx th{color:var(--dim);font-size:10px;letter-spacing:.1em;text-transform:uppercase;
  padding:0 4px 3px;position:sticky;top:0;background:rgba(4,8,16,.95)}
#mtx td{padding:2px 4px}
#mtx tr.ep{cursor:pointer}
#mtx tr.ep:hover td{background:rgba(34,211,238,.07)}
#mtx tr.ep.sel td{background:rgba(34,211,238,.13)}
#mtx td.name{color:var(--txt);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;
  max-width:190px}
.cell{display:inline-block;width:100%;text-align:center;border-radius:4px;padding:1px 0;
  border:1px solid transparent;font-size:10px;letter-spacing:.06em}
.c-done{background:rgba(163,230,53,.16);border-color:rgba(163,230,53,.4);color:#dcffa8}
.c-run{background:rgba(34,211,238,.16);border-color:rgba(34,211,238,.5);color:#c8f6ff;
  animation:pulse 1.2s ease-in-out infinite}
.c-todo{background:rgba(255,255,255,.03);border-color:rgba(255,255,255,.07);color:#3d4c63}
.c-fail{background:rgba(251,113,133,.16);border-color:rgba(251,113,133,.45);color:#ffd9df}
.legend{display:flex;gap:10px;color:var(--dim);font-size:10.5px;padding-top:6px}
/* fullscreen picker */
body.zoom main{grid-template-columns:1fr}
body.zoom .col:first-child,body.zoom #prevcard{display:none}
body.zoom #pnpcard{position:fixed;inset:52px 10px 10px;z-index:50}
tr.ep.failed{opacity:.85}
tr.ep.failed .name{color:#ff8f8f}
td.failcell{text-align:left;color:var(--dim);font-size:10px;white-space:nowrap;
  overflow:hidden;text-overflow:ellipsis;max-width:0}
td.failcell .why{margin-left:8px;opacity:.75}
.cell.c-shared{background:#3a3410;color:#e8d75a;border-color:#6b5f1a}
.cell.c-fail{background:rgba(255,93,93,.16);color:#ff5d5d;border-color:#ff5d5d}
#banner{display:none;margin:0 0 10px;padding:9px 12px;border:1px solid #f5a524;
  border-radius:6px;background:rgba(245,165,36,.09);color:#f5a524;
  font:12px/1.5 var(--mono);white-space:pre-wrap}
</style></head><body>
<div class="wrap">
  <header>
    <div class="logo">CEI<b>·</b>2 <span style="color:var(--dim);letter-spacing:.1em">PIPELINE CONTROL</span></div>
    <div class="chip"><span class="dot"></span><s id="hstate">live</s></div>
    <div class="chip">elapsed <s id="helapsed">–</s></div>
    <div class="chip">target <s id="htarget">–</s></div>
    <div class="chip">cameras <s id="hcams">–</s></div>
    <div class="grow"></div>
    <div class="chip">picks answered <s id="hpicks">0</s></div>
  </header>
  <div id="banner"></div>
  <main>
    <div class="col">
      <div class="card" style="flex:1.2"><h2>episodes · resume state
        <span class="grow"></span><span id="mtxsum" style="color:var(--dim)"></span></h2>
        <div class="body" id="mtx-wrap">
          <table id="mtx"></table>
          <div class="legend"><span class="cell c-done" style="width:34px">done</span>
            <span class="cell c-run" style="width:34px">now</span>
            <span class="cell c-todo" style="width:34px">todo</span>
            <span>· click a row to preview it</span></div>
        </div>
      </div>
      <div class="card"><h2>stages</h2><div class="body" id="stages"></div></div>
      <div class="card" style="flex:1"><h2>event stream</h2>
        <div class="body" id="log"></div></div>
    </div>
    <div class="col">
      <div class="card" id="prevcard">
        <h2>previews · straight off disk, nothing re-encoded
          <span class="grow"></span>
          <select id="pvep"></select><select id="pvcam"></select>
          <button class="mini" id="pvreload">reload</button>
        </h2>
        <div class="body pad0" style="padding:11px 13px">
          <div class="tiles" id="tiles"></div>
        </div>
      </div>
      <div class="card" id="pnpcard">
        <h2><span id="pnptitle">operator station · PnP warm start</span>
            <span class="grow"></span><span id="pnpmeta" style="color:var(--dim)"></span>
            <button class="mini" id="zoom" title="expand the picker to the full window">⤢ expand</button></h2>
        <div id="pnpwrap">
          <iframe id="pnpframe" style="display:none"></iframe>
          <div class="overlay idle" id="pnpidle">
            <h3>NO ACTION REQUIRED</h3>
            <div>The pipeline has every camera pose it needs so far.<br>
            When a camera needs a warm start it will appear here automatically.</div>
          </div>
          <div class="overlay" id="pnploading" style="display:none">
            <div class="ring"></div><div id="pnploadtxt">preparing picker…</div>
          </div>
          <div id="pnpreview" style="display:none">
            <div id="revhead">
              <span id="revstats"></span>
              <span class="grow"></span>
              <span class="hint">projected URDF in <b style="color:#ff5d5d">red</b>,
                SAM3 mask left uncovered in <b style="color:#39d98a">green</b></span>
            </div>
            <video id="revvid" controls autoplay muted loop playsinline preload="auto"></video>
            <div id="revbtns">
              <button class="big-btn ok" id="revok">✓ approve — use this extrinsic</button>
              <button class="big-btn no" id="revno">✕ discard — pick the pose again</button>
            </div>
          </div>
        </div>
      </div>
    </div>
  </main>
</div>
<script>
const $=id=>document.getElementById(id);
// Every request is resolved against the path this page was served from, so the
// dashboard works unchanged when it is reached through a path-prefixed proxy
// (JupyterHub/VS Code/k8s ingress: https://host/proxy/8100/) and when the URL
// has no trailing slash — plain relative urls would resolve against the parent
// directory there and 404.
let BASE=location.pathname.replace(/[^/]*$/,'');
// …but a proxy path with no trailing slash (/proxy/8100) is indistinguishable
// from a file, and stripping is then wrong. Try the whole path as a directory
// once, and adopt whichever base the API actually answers on.
const ALT=location.pathname.replace(/\/*$/,'')+'/';
let baseOk=false;
const U=p=>BASE+String(p).replace(/^\/+/,'');
async function api(p){
  const r=await fetch(U(p),{cache:'no-store'});
  if(r.ok){baseOk=true;return r;}
  if(!baseOk&&ALT!==BASE){
    const alt=await fetch(ALT+p,{cache:'no-store'});
    if(alt.ok){BASE=ALT;baseOk=true;return alt;}
  }
  return r;
}
let bannerMsg=null;
function banner(msg){
  if(msg===bannerMsg) return;                 // don't thrash the DOM
  bannerMsg=msg; const b=$('banner');
  if(!msg){b.style.display='none';b.textContent='';return;}
  b.textContent=msg; b.style.display='block';
}
let shownId=null, lastEvents=0;
const fmt=s=>{s=Math.max(0,Math.round(s));const h=(s/3600)|0,m=((s%3600)/60)|0;
  return h?`${h}h${String(m).padStart(2,'0')}m`:(m?`${m}m${String(s%60).padStart(2,'0')}s`:`${s}s`);};

function markRunning(d){
  const now={};
  for(const r of d.stages){
    if(r.status==='START') now[`${r.stage}|${r.tag}`]=true;
  }
  runningNow=now;
}

function stages(d){
  const order=['droid2cei','sam3','propainter','align','extrinsic','fit_cei','render','composite','finalize'];
  const keys=Object.keys(d.by_stage).sort((a,b)=>{
    const ia=order.indexOf(a),ib=order.indexOf(b);
    return (ia<0?99:ia)-(ib<0?99:ib)||a.localeCompare(b);});
  if(!keys.length){$('stages').innerHTML='<div style="color:var(--dim)">waiting for the first stage…</div>';return;}
  let h='';
  for(const k of keys){
    const b=d.by_stage[k],tot=b.ok+b.fail+b.running||1;
    const pct=Math.round(100*b.ok/tot);
    h+=`<div class="stat"><span>${k}</span><span>`
      +`<b>${b.ok}</b> ok${b.running?` · <span class="s-START">${b.running} running</span>`:''}`
      +`${b.fail?` · <span class="s-FAIL">${b.fail} fail</span>`:''}</span></div>`
      +`<div class="bar"><i style="width:${pct}%"></i></div>`;
  }
  $('stages').innerHTML=h;
}

function log(d){
  if(d.events.length===lastEvents)return; lastEvents=d.events.length;
  const cls=s=>s==='START'?'s-START':s==='OK'?'s-OK':s.startsWith('FAIL')?'s-FAIL':
    s.indexOf('PnP')>=0?'s-NEEDS':'s-NOTE';
  $('log').innerHTML=d.events.slice().reverse().map(e=>{
    const t=new Date(e.t*1000).toTimeString().slice(0,8);
    return `<div>${t} <span class="pill ${cls(e.status)}">${e.status}</span> <b>${e.text}</b></div>`;
  }).join('');
}

function pnp(d){
  const a=d.pnp.active, card=$('pnpcard');
  $('hpicks').textContent=d.pnp.answered;
  if(!a){
    card.classList.remove('alert');
    $('pnptitle').textContent='operator station · PnP warm start';
    $('pnpmeta').textContent=d.pnp.answered?`${d.pnp.answered} answered`:'';
    $('pnpframe').style.display='none'; $('pnploading').style.display='none';
    $('pnpidle').style.display='flex'; shownId=null; return;
  }
  card.classList.add('alert');
  $('pnpmeta').textContent=`${a.camera} · ${a.episode} · waiting ${fmt(a.waiting_s)}`
    + (a.attempt>1?` · attempt ${a.attempt}`:'');
  $('pnpidle').style.display='none';

  // ── review phase: watch the finished fit and accept or discard it ──
  if(a.phase==='review'){
    $('pnptitle').innerHTML=`<span class="big">◆ REVIEW THE FIT</span>`;
    $('pnpframe').style.display='none'; $('pnploading').style.display='none';
    reviewId=a.id;
    const st=a.fit_stats||{};
    const num=v=>(v==null?'–':(+v).toFixed(3));
    $('revstats').textContent=`IoU ${num(st.iou_init)} -> ${num(st.iou_final)}`
      + (st.kept_initial?'  (CMA-ES kept your pick)':'');
    if(a.has_overlay){
      const src=U(a.overlay_url)+`?v=${a.id}.${a.attempt}`;
      const v=$('revvid');
      if(v.dataset.src!==src){v.dataset.src=src;v.src=src;}
      $('pnpreview').style.display='flex';
    }else{
      $('pnpreview').style.display='none';
      $('pnploading').style.display='flex';
      $('pnploadtxt').textContent='rendering the overlay video…';
    }
    return;
  }
  $('pnpreview').style.display='none'; reviewId=null;
  $('revvid').removeAttribute('src'); $('revvid').dataset.src='';
  $('pnptitle').innerHTML=`<span class="big">◆ OPERATOR ACTION REQUIRED</span>`;
  if(a.status==='ready'){
    $('pnploading').style.display='none';
    // A new attempt must reload the picker so the discarded points are gone.
    const want=a.id+'#'+a.attempt;
    if(shownId!==want){shownId=want;$('pnpframe').src=U(a.url)+`?attempt=${a.attempt}`;}
    $('pnpframe').style.display='block';
  }else if(a.status==='failed'){
    $('pnpframe').style.display='none';$('pnploading').style.display='flex';
    $('pnploadtxt').innerHTML=`<span class="s-FAIL">picker failed:</span><br>${a.error||''}`;
  }else{
    $('pnpframe').style.display='none';$('pnploading').style.display='flex';
    $('pnploadtxt').textContent='preparing picker (loading video, masks and meshes)…';
  }
}

let reviewId=null;
async function decide(decision){
  if(!reviewId) return;
  const ok=$('revok'), no=$('revno');
  ok.disabled=no.disabled=true;
  try{
    const r=await fetch(U(`api/pnp/${reviewId}/decide`),{method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({decision})});
    if(!r.ok) throw new Error(`HTTP ${r.status}`);
    $('pnpreview').style.display='none';
    $('pnploading').style.display='flex';
    $('pnploadtxt').textContent = decision==='approve'
      ? 'approved — the pipeline is resuming…'
      : 'discarded — reopening the picker…';
    reviewId=null; shownId=null;
    tick();                                   // reflect the new state at once
  }catch(e){
    banner(`could not submit the decision: ${e.message||e}`);
  }finally{ ok.disabled=no.disabled=false; }
}
$('revok').addEventListener('click',()=>decide('approve'));
$('revno').addEventListener('click',()=>decide('reject'));

let art=null, pvEp=null, pvCam=null, maskTimer=null, maskI=0, runningNow={};

function cell(state,label){return `<span class="cell c-${state}">${label}</span>`;}
let mtxSig='';
function renderMatrix(){
  if(!art){return;}
  const cams=art.cameras, t=$('mtx');
  let head='<tr><th style="text-align:left">episode</th><th>cei</th><th>align</th>';
  for(const c of cams) head+=`<th>mask ${c}</th><th>inp ${c}</th>`
      +`<th title="camera extrinsic for THIS episode">ext ${c}</th><th>render ${c}</th>`;
  head+='</tr>';
  let done=0, total=0;
  const rows=art.episodes.map(e=>{
    const busy=k=>runningNow[k]?'run':null;
    // droid2cei could not convert it (e.g. timestamps outside
    // --max_time_delta_ms). It is excluded from every later stage, so say so
    // instead of leaving a row of empty cells that looks like pending work.
    if(e.failed){
      const why=String(e.failed).replace(/"/g,'&quot;');
      return `<tr class="ep failed" data-ep="${e.episode}" title="excluded: ${why}">`
        +`<td class="name">${e.episode}</td>`
        +`<td colspan="${2+cams.length*4}" class="failcell">`
        +`<span class="cell c-fail">FAILED</span> droid2cei — excluded from this run`
        +`<span class="why">${why}</span></td></tr>`;
    }
    let tds=`<td class="name" title="${e.episode}">${e.episode}</td>`;
    tds+=`<td>${cell(e.cei?'done':(busy('droid2cei|'+e.episode)||'todo'),e.cei?'ok':'–')}</td>`;
    tds+=`<td>${cell(e.align?'done':(busy('align|'+e.episode)||'todo'),e.align?'ok':'–')}</td>`;
    for(const c of cams){
      const a=e.cameras[c]||{};
      const m=a.masks>0, ip=a.inpainted, rd=a.composite;
      const xs=a.extrinsic||{}, own=xs.source==='episode', shd=xs.source==='pooled';
      total+=4; done+=(m?1:0)+(ip?1:0)+(rd?1:0)+(own?1:0);
      tds+=`<td>${cell(m?'done':(busy('sam3|'+e.episode+'['+c+']')||busy('fused|'+e.episode+'['+c+']')||'todo'),m?a.masks:'–')}</td>`;
      tds+=`<td>${cell(ip?'done':(busy('propainter|'+e.episode+'['+c+']')||'todo'),ip?'ok':'–')}</td>`;
      const xlab=own?(xs.iou!=null?xs.iou.toFixed(2):'ok')
                    :(shd?(xs.iou!=null?xs.iou.toFixed(2):'pooled'):'–');
      const xst=own?'done':(busy('extrinsic|'+e.episode+'['+c+']')||(shd?'shared':'todo'));
      const xtip=own?`this episode's own fit${xs.iou!=null?` — IoU ${xs.iou.toFixed(4)}`:''}`
                    :(shd?`assigned a pooled pose (${xs.status||'copied'})`
                         +`${xs.iou!=null?` — IoU ${xs.iou.toFixed(4)}`:''}`
                         :'not estimated yet');
      tds+=`<td title="${xtip}">${cell(xst,xlab)}</td>`;
      tds+=`<td>${cell(rd?'done':(busy('render|'+e.episode+'['+c+']')||'todo'),rd?'ok':'–')}</td>`;
    }
    return `<tr class="ep${e.episode===pvEp?' sel':''}" data-ep="${e.episode}">${tds}</tr>`;
  }).join('');
  const sig=head+rows+pvEp;
  if(sig!==mtxSig){mtxSig=sig;t.innerHTML=head+rows;}
  const ex=art.extrinsics||{};
  const exTxt=Object.keys(ex).map(c=>`${c}:${ex[c]?'ok':'todo'}`).join(' ');
  $('mtxsum').textContent=`${done}/${total} artefacts · extrinsic ${exTxt}`;
}
$('mtx').addEventListener('click',e=>{
  const tr=e.target.closest('tr.ep'); if(!tr) return;
  pvEp=tr.dataset.ep; $('pvep').value=pvEp; renderTiles(); renderMatrix();
});
$('zoom').addEventListener('click',()=>{
  document.body.classList.toggle('zoom');
  $('zoom').textContent=document.body.classList.contains('zoom')?'⤡ shrink':'⤢ expand';
});

const TILES=[['extrinsic_overlay','extrinsic fit overlay (red=URDF, green=mask missed)'],
             ['masks','segmentation'],['inpainted','inpainted background'],
             ['composite','composite (target robot)'],['source','source video'],
             ['robot','robot render (alpha)']];
let tilesBuilt=false, maskKey='', maskN=0;

function buildTiles(){
  // Build the shells ONCE. Re-creating them on every poll would restart any video
  // the operator is watching (and reset the mask animation), so from here on only
  // the parts that actually changed are touched.
  $('tiles').innerHTML=TILES.map(([k,label])=>
    `<div class="tile" data-k="${k}"><h4>${label}<s class="badge missing">–</s></h4>`
    +`<div class="slot"></div></div>`).join('');
  tilesBuilt=true;
}

function setBadge(tile,text,cls){
  const b=tile.querySelector('.badge');
  if(b.textContent!==text||b.className!=='badge '+cls){b.textContent=text;b.className='badge '+cls;}
}

function updateTiles(){
  if(!art||!pvEp||!pvCam){$('tiles').innerHTML=
    '<div style="color:var(--dim)">no episodes yet</div>';tilesBuilt=false;return;}
  if(!tilesBuilt) buildTiles();
  const row=art.episodes.find(e=>e.episode===pvEp)||{cameras:{}};
  const a=row.cameras[pvCam]||{};
  for(const [kind,label] of TILES){
    const tile=$('tiles').querySelector(`.tile[data-k="${kind}"]`);
    if(!tile) continue;
    const slot=tile.querySelector('.slot');
    if(kind==='masks'){
      const n=a.masks||0;
      setBadge(tile,n?`${n} frames`:'pending',n?'ready':'missing');
      const key=`${pvEp}|${pvCam}|${n>0}`;
      if(key!==maskKey){
        maskKey=key; maskN=Math.min(12,n);
        if(maskTimer){clearInterval(maskTimer);maskTimer=null;}
        if(n){
          slot.innerHTML='<img class="m" id="maskimg" alt="segmentation">';
          const img=$('maskimg'); maskI=0;
          const step=()=>{
            if(document.hidden) return;      // a background tab costs nothing
            img.src=U(`mask/${encodeURIComponent(pvEp)}/${pvCam}/${maskI%maskN}?v=${maskI}`);
            maskI++;};
          step(); maskTimer=setInterval(step,400);
        }else{
          slot.innerHTML='<div class="none">SAM3 masks not written yet</div>';
        }
      }
      continue;
    }
    const ok=!!a[kind];
    const writing=(a.writing||[]).indexOf(kind)>=0;
    setBadge(tile,ok?'ready':(writing?'writing…':'pending'),
             ok?'ready':(writing?'wr':'missing'));
    const src=ok?U(`media/${kind}/${encodeURIComponent(pvEp)}/${pvCam}`):null;
    const vid=slot.querySelector('video');
    if(ok){
      // Leave an existing element with the SAME source completely alone — that is
      // what lets a video keep playing across refreshes.
      if(!vid||vid.dataset.src!==src){
        slot.innerHTML=`<video class="m" preload="none" controls muted loop playsinline`
          +` src="${src}" data-src="${src}"></video>`;
      }
    }else{
      const want=writing?'still being written — will appear when the stage finishes'
                        :'not produced yet';
      const cur=slot.querySelector('.none');
      if(!cur||cur.textContent!==want) slot.innerHTML=`<div class="none">${want}</div>`;
    }
  }
}
const renderTiles=updateTiles;      // keep the old call sites working

async function loadArtifacts(force){
  try{
    const r=await api('api/artifacts');
    if(!r.ok) throw new Error(`GET ${U('api/artifacts')} -> HTTP ${r.status}`);
    const d=await r.json();
    art=d;
    const eps=d.episodes.map(e=>e.episode);
    const sel=$('pvep');
    if(sel.options.length!==eps.length){
      sel.innerHTML=eps.map(e=>`<option value="${e}">${e}</option>`).join('');
    }
    if(!pvEp||!eps.includes(pvEp)) pvEp=eps[0]||null;
    sel.value=pvEp||'';
    const cs=$('pvcam');
    if(cs.options.length!==d.cameras.length){
      cs.innerHTML=d.cameras.map(c=>`<option value="${c}">${c}</option>`).join('');
    }
    if(!pvCam||!d.cameras.includes(pvCam)) pvCam=d.cameras[0]||null;
    cs.value=pvCam||'';
    renderTiles(); renderMatrix();
    banner(null);
  }catch(e){banner(`cannot load artifacts: ${e.message||e}`);}
}
$('pvep').addEventListener('change',e=>{pvEp=e.target.value;renderTiles();});
$('pvcam').addEventListener('change',e=>{pvCam=e.target.value;renderTiles();});
$('pvreload').addEventListener('click',()=>loadArtifacts(true));

async function tick(){
  try{
    const r=await api('api/state');
    if(!r.ok) throw new Error(`GET ${U('api/state')} -> HTTP ${r.status}`);
    const d=await r.json();
    $('helapsed').textContent=fmt(d.elapsed_s);
    $('htarget').textContent=d.run.target||'–';
    $('hcams').textContent=(d.run.cameras||[]).join(' ')||'–';
    if(d.finished){$('hstate').textContent=d.finished.rc?'finished (errors)':'finished';
      $('hstate').className=d.finished.rc?'s-FAIL':'done';}
    markRunning(d); stages(d); log(d); pnp(d); renderMatrix();
    banner(null);
  }catch(e){$('hstate').textContent='disconnected';
            banner(`cannot reach the dashboard API: ${e.message||e} `
                   +`(page base ${BASE})`);}
  setTimeout(tick,1200);
}
tick();
// Artifacts change slowly (a stage has to finish), so poll them rarely: the
// listing is a handful of stat() calls, and it is cached server-side anyway.
loadArtifacts();
setInterval(()=>{if(!document.hidden) loadArtifacts();},8000);
document.addEventListener('visibilitychange',()=>{if(!document.hidden) loadArtifacts();});
</script></body></html>
"""
