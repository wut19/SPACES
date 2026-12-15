#!/usr/bin/env python3
"""Dashboard protocol test: progress, PnP request, blocking, hand-back.

Checks the contract the pipeline depends on, without a browser or a GPU:

1. the dashboard serves its page and a JSON state snapshot;
2. ``fit_cei`` can POST a warm-start request and gets an id back;
3. that request shows up as the **active** one for the operator;
4. a requester **blocks** until the pose is saved — the whole point, since the
   extrinsic stage (and every render behind it) waits on this;
5. writing ``init_extrinsic.json`` (what the picker's Save does) releases it and
   the request flips to ``done``;
6. stage events land in the snapshot so the page can render progress.

Run::

    python tests/test_dashboard.py
"""

from __future__ import annotations

import json
import os
import argparse
import http.client
import re
import sys
import urllib.parse
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if os.path.join(_REPO, "src") not in sys.path:
    sys.path.insert(0, os.path.join(_REPO, "src"))

from spaces.pipeline.dashboard import Dashboard, DashboardState   # noqa: E402


def _get(url: str, timeout: float = 10.0):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        body = r.read()
    try:
        return r.status, json.loads(body)
    except Exception:
        return r.status, body


def _post(url: str, payload: dict, timeout: float = 10.0):
    req = urllib.request.Request(url, method="POST",
                                data=json.dumps(payload).encode(),
                                headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status, json.loads(r.read())


def _make_synthetic_episode(root: Path, camera: str = "ext1", n: int = 4) -> Path:
    """A minimal CEI episode (JSON + video) so the picker can actually load.

    Enough for the mounting test: the real URDF from ``assets/`` driven by a few
    qpos frames, and a tiny video for the photo pane. No masks (optional).
    """
    import cv2
    import numpy as np

    name = "synthEp"
    ep_dir = root / name / name
    ep_dir.mkdir(parents=True, exist_ok=True)
    w, h = 160, 120
    vw = cv2.VideoWriter(str(ep_dir / f"{camera}.mp4"),
                         cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    rng = np.random.default_rng(0)
    for _ in range(n):
        vw.write(rng.integers(0, 60, (h, w, 3), dtype=np.uint8))
    vw.release()

    home = [0.0, -0.6, 0.0, -2.2, 0.0, 1.6, 0.0, 0.0]
    frames = []
    for i in range(n):
        q = list(home)
        q[0] += 0.1 * i
        frames.append({"joint_positions": q[:7], "gripper_position": 0.0, "qpos": q})
    cam = {"file": f"{camera}.mp4",
           "intrinsics": {"available": False},
           "extrinsics": {"available": False},
           "source_size": {"width": 1280, "height": 720},
           "output_size": {"width": w, "height": h},
           "downsample": {"scale_x": w / 1280.0, "scale_y": h / 720.0}}
    (ep_dir / f"{name}.json").write_text(json.dumps({
        "format": "cei_droid_episode", "episode_name": name,
        "frames": frames, "cameras": {camera: cam}}))
    return ep_dir / f"{name}.json"


def _check_mounted_picker(base: str, fails: list) -> None:
    """The picker must be reachable *through* the dashboard, under its prefix."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "droid_cei"
        ep = _make_synthetic_episode(root)
        out = Path(tmp) / "warm"
        out.mkdir()
        code, info = _post(f"{base}/api/pnp/request", {
            "episode_json": str(ep), "camera": "ext1", "output": str(out)})
        rid = info["id"]
        status, err = None, None
        for _ in range(180):
            _, st = _get(f"{base}/api/pnp/{rid}")
            status, err = st["status"], st.get("error")
            if status in ("ready", "failed"):
                break
            time.sleep(1.0)
        if status != "ready":
            fails.append(f"mounted picker did not become ready: {status} {err}")
            return
        code, page = _get(f"{base}/pnp/{rid}/")
        # The dashboard serves its OWN picker front-end (fitted to the panel), not
        # the standalone page — check for its distinctive markup.
        for marker in (b'id="chips"', b"solve PnP", b"save warm start", b"three.js"):
            if marker not in page:
                fails.append(f"picker page missing {marker!r} (code={code})")
        code, meta = _get(f"{base}/pnp/{rid}/meta")
        if code != 200 or not meta.get("n_frames"):
            fails.append(f"picker /meta not served through the prefix: {code} {meta}")
        code, idx = _get(f"{base}/pnp/{rid}/mesh_index")
        if code != 200 or not idx:
            fails.append(f"picker /mesh_index not served: {code}")
        code, jpg = _get(f"{base}/pnp/{rid}/frame/0.jpg")
        if code != 200 or len(jpg) < 100:
            fails.append(f"picker /frame not served: {code}")
        if not fails:
            print(f"  ok: picker mounted at /pnp/{rid}/ serves page, meta "
                  f"({meta['n_frames']} frames), {len(idx)} meshes and photos")


def _check_previews(fails: list) -> None:
    """Previews must serve stage outputs *as they are* — no transcoding.

    Checks the listing, byte-range mp4 serving (so the browser can scrub without
    downloading), mask PNG serving, and that a not-yet-produced artefact 404s
    cleanly instead of erroring.
    """
    import urllib.error

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ep, inner, cam = "ep0", "ep0", "ext1"
        # a "source" mp4, an episode JSON and a couple of "masks", laid out the way
        # the pipeline does
        (root / "cei" / ep / inner).mkdir(parents=True)
        (root / "cei" / ep / inner / f"{inner}.json").write_text("{}")
        vid = root / "cei" / ep / inner / f"{cam}.mp4"
        vid.write_bytes(b"\x00\x01FAKEMP4" * 4096)          # 32 KB of bytes
        # Pretend droid2cei wrote it a while ago: a *fresh* file is deliberately
        # withheld from the UI until it stops growing (see _complete_mp4).
        os.utime(vid, (time.time() - 60, time.time() - 60))
        mdir = root / "inter" / ep / inner / "masks" / cam / "masks"
        mdir.mkdir(parents=True)
        for i in range(3):
            (mdir / f"{i:05d}.png").write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64))

        state = DashboardState({
            "target": "franka_leap", "cameras": [cam], "episode_list": [ep],
            "cei_root": str(root / "cei"), "mask_root": str(root / "inter"),
            "inpainted_root": str(root / "inter"), "render_root": str(root / "inter"),
        })
        dash = Dashboard(state, host="127.0.0.1", port=8217)
        b = dash.start().rstrip("/")
        try:
            _, art = _get(f"{b}/api/artifacts")
            ep_row = art["episodes"][0]
            row = ep_row["cameras"][cam]
            if not row["source"] or row["masks"] != 3:
                fails.append(f"artifact listing wrong: {row}")
            if row["inpainted"] or row["composite"]:
                fails.append("listing claims artefacts that do not exist")
            # resume view: per-episode cei/align + per-camera extrinsic state
            for key in ("cei", "align"):
                if key not in ep_row:
                    fails.append(f"listing missing resume field {key!r}")
            if ep_row.get("cei") is not True:
                fails.append("cei episode JSON present but reported as missing")
            if ep_row.get("align") is not False:
                fails.append("align reported done without a qpos file")
            if "extrinsics" not in art or cam not in art["extrinsics"]:
                fails.append("listing missing per-camera extrinsic state")

            req = urllib.request.Request(f"{b}/media/source/{ep}/{cam}")
            req.add_header("Range", "bytes=100-199")
            with urllib.request.urlopen(req, timeout=10) as r:
                body, code = r.read(), r.status
                crange = r.headers.get("Content-Range")
                accept = r.headers.get("Accept-Ranges")
            if code != 206 or len(body) != 100:
                fails.append(f"range request wrong: {code} {len(body)} bytes")
            if not crange or not crange.startswith("bytes 100-199/"):
                fails.append(f"Content-Range wrong: {crange}")
            if accept != "bytes":
                fails.append("Accept-Ranges not advertised (no scrubbing)")

            code, png = _get(f"{b}/mask/{ep}/{cam}/0")
            if code != 200 or not png.startswith(b"\x89PNG"):
                fails.append("mask PNG not served")

            try:
                _get(f"{b}/media/composite/{ep}/{cam}")
                fails.append("a missing artefact did not 404")
            except urllib.error.HTTPError as exc:
                if exc.code != 404:
                    fails.append(f"missing artefact gave {exc.code}, expected 404")
            # a video that is STILL BEING WRITTEN must not be advertised as ready:
            # handing a half-written mp4 to the browser makes it stop partway
            ipdir = root / "inter" / ep / inner / "inpainted" / cam / cam
            ipdir.mkdir(parents=True)
            half = ipdir / "inpaint_out.mp4"
            half.write_bytes(b"\x00" * 1024)          # just created => not settled
            state.artifacts._cache = (0.0, [])         # bypass the listing cache
            _, art2 = _get(f"{b}/api/artifacts")
            r2 = art2["episodes"][0]["cameras"][cam]
            if r2["inpainted"]:
                fails.append("a just-written mp4 was advertised as ready")
            if "inpainted" not in (r2.get("writing") or []):
                fails.append(f"in-progress mp4 not flagged as writing: {r2.get('writing')}")
            os.utime(half, (time.time() - 60, time.time() - 60))   # pretend it settled
            state.artifacts._cache = (0.0, [])
            _, art3 = _get(f"{b}/api/artifacts")
            r3 = art3["episodes"][0]["cameras"][cam]
            if not r3["inpainted"]:
                fails.append("a settled mp4 was not advertised as ready")
            if r3.get("writing"):
                fails.append(f"settled mp4 still flagged as writing: {r3.get('writing')}")

            if not fails:
                print("  ok: an mp4 still being written is withheld (shown as "
                      "'writing…') and appears once it settles")
                print("  ok: previews list artefacts (+ resume state: cei/align/"
                      "extrinsic), serve byte ranges and mask PNGs, 404 cleanly "
                      "when a stage has not run")
        finally:
            dash.stop()


def _check_proxy_safety(base: str, rid: str, fails: list) -> None:
    """The page must work when it is reached through a path-prefixed proxy.

    Cloud platforms expose a port under a prefix (https://host/proxy/8100/), so
    any url the page builds from the document root escapes the prefix and 404s.
    Every request therefore has to be resolved against location.pathname.
    """
    code, page = _get(f"{base}/")
    if isinstance(page, (dict, list)):
        fails.append("dashboard page came back as JSON")
        return
    html = page.decode() if isinstance(page, bytes) else str(page)
    if "location.pathname" not in html:
        fails.append("page does not derive its base from location.pathname")
    # no fetch()/src= aimed at the document root
    for pat in (r"fetch\('/", r'fetch\("/', r"src=`/", r"\.src='/"):
        if re.search(pat, html):
            fails.append(f"page builds a root-absolute url ({pat}) — breaks behind a proxy")
    for ep in ("api/state", "api/artifacts"):
        if f"api('{ep}')" not in html:
            fails.append(f"{ep} is not fetched through the base-aware helper")
    if "$('pnpframe').src=U(" not in html:
        fails.append("the picker iframe url is not resolved against the page base")

    # /pnp/<id> without the trailing slash must redirect, or the picker's own
    # relative fetches ('./meta') resolve one level too high
    conn = http.client.HTTPConnection(urllib.parse.urlparse(base).netloc, timeout=10)
    conn.request("GET", f"/pnp/{rid}")
    r = conn.getresponse()
    loc = r.getheader("Location")
    r.read(); conn.close()
    if r.status not in (301, 302, 307, 308):
        fails.append(f"/pnp/<id> did not redirect (status={r.status})")
    elif loc != f"{rid}/":
        fails.append(f"redirect Location {loc!r} is not relative — a proxy prefix "
                     f"would be lost")
    else:
        print("  ok: proxy-safe urls + /pnp/<id> -> <id>/ relative redirect")


def _check_review(base: str, fails: list) -> None:
    """The approve / discard-and-re-pick step after a fit finishes.

    A saved pose is only a warm start: CMA-ES refines it and can still land on a
    wrong pose that scores plausibly. So the fit is handed back with its overlay
    video and the pipeline stays blocked until a human accepts it — or discards
    it, which must rewind the SAME request to the pick phase so the operator can
    pick again without the panel losing the picker it already built.
    """
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "ext1_ext_param"
        (out / "warm").mkdir(parents=True)
        overlay = out / "overlay.mp4"
        overlay.write_bytes(b"\x00\x00\x00\x18ftypmp42" + b"y" * 4096)

        code, info = _post(f"{base}/api/pnp/request", {
            "episode_json": str(Path(tmp) / "ep" / "ep" / "ep.json"),
            "camera": "ext1", "output": str(out / "warm")})
        if code != 201:
            fails.append(f"review: request not accepted ({code})")
            return
        rid = info["id"]
        if info.get("phase") != "pick":
            fails.append(f"review: a new request should start in the pick phase, got "
                         f"{info.get('phase')!r}")

        # ── the fit finished: hand it back for review ──
        code, r = _post(f"{base}/api/pnp/{rid}/review",
                        {"overlay": str(overlay),
                         "fit_stats": {"iou_init": 0.11, "iou_final": 0.71,
                                       "kept_initial": False}})
        if code != 200 or r.get("phase") != "review":
            fails.append(f"review: submit failed ({code}, phase={r.get('phase')!r})")
            return
        if not r.get("has_overlay"):
            fails.append("review: the overlay was not registered")
        _, snap = _get(f"{base}/api/state")
        act = snap["pnp"]["active"]
        # a review awaiting a decision outranks any pose still to be picked
        if not act or act["id"] != rid or act["phase"] != "review":
            fails.append(f"review: the panel is not showing the review ({act})")
        if (act or {}).get("fit_stats", {}).get("iou_final") != 0.71:
            fails.append("review: fit stats did not reach the page")
        if snap["pnp"]["pending"] < 1:
            fails.append(f"review: a fit awaiting review must count as pending "
                         f"({snap['pnp']})")

        # ── the overlay must be served, with byte ranges (the browser scrubs) ──
        code, body = _get(f"{base}/media/overlay/{rid}")
        if code != 200 or len(body) != overlay.stat().st_size:
            fails.append(f"review: overlay not served whole ({code}, {len(body)}B)")
        conn = http.client.HTTPConnection(urllib.parse.urlparse(base).netloc, timeout=10)
        conn.request("GET", f"/media/overlay/{rid}", headers={"Range": "bytes=0-99"})
        rr = conn.getresponse(); chunk = rr.read(); conn.close()
        if rr.status != 206 or len(chunk) != 100:
            fails.append(f"review: overlay range request failed ({rr.status}, {len(chunk)}B)")

        # ── discard: rewinds to the pick phase, bumps the attempt, drops the pose ──
        init = Path(info["init_json"])
        init.parent.mkdir(parents=True, exist_ok=True)
        init.write_text("{}")
        code, r = _post(f"{base}/api/pnp/{rid}/decide", {"decision": "reject"})
        if code != 200 or r.get("decision") != "reject":
            fails.append(f"review: reject not recorded ({code}, {r.get('decision')!r})")
        if init.is_file():
            fails.append("review: a discarded pose must be deleted, or the fitter "
                         "would refine the pose that was just rejected")
        if r.get("attempt") != 2:
            fails.append(f"review: attempt not bumped ({r.get('attempt')})")
        # the fitter acknowledges and the request becomes pickable again
        _post(f"{base}/api/pnp/{rid}/rewind", {})
        _, st = _get(f"{base}/api/pnp/{rid}")
        if st.get("phase") != "pick" or st.get("decision") is not None:
            fails.append(f"review: a discarded request must return to the picker ({st})")

        # ── second attempt, then approve ──
        _post(f"{base}/api/pnp/{rid}/review",
              {"overlay": str(overlay), "fit_stats": {"iou_final": 0.74}})
        code, r = _post(f"{base}/api/pnp/{rid}/decide", {"decision": "approve"})
        if code != 200 or r.get("decision") != "approve":
            fails.append(f"review: approve not recorded ({code}, {r})")
        _, snap = _get(f"{base}/api/state")
        if (snap["pnp"]["active"] or {}).get("id") == rid:
            fails.append("review: an approved fit must leave the operator station")
        if not any(r["id"] == rid and r["decision"] == "approve"
                   for r in snap["pnp"]["all"]):
            fails.append(f"review: the approval was not recorded ({snap['pnp']['all']})")
        try:
            code, _r = _post(f"{base}/api/pnp/{rid}/decide", {"decision": "maybe"})
        except urllib.error.HTTPError as exc:
            code = exc.code
        if code != 400:
            fails.append(f"review: an invalid decision must be rejected ({code})")
        print("  ok: fit review — overlay served (+ranges), discard rewinds to the "
              "picker and drops the pose, approve releases the pipeline")


def _check_overlay_is_browser_playable(fails: list) -> None:
    """The review video must be H.264: the panel plays it in a <video> element.

    cv2.VideoWriter's default (mp4v / MPEG-4 part 2) writes a perfectly valid
    file that NO browser decodes — the player just stays blank, which looks
    exactly like "the review cannot be visualized".
    """
    import shutil
    import subprocess

    if not shutil.which("ffprobe") or not shutil.which("ffmpeg"):
        print("  .. skipped: ffmpeg/ffprobe not installed")
        return
    import numpy as np
    from spaces.extrinsic.overlay import _VideoOut

    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "overlay.mp4"
        vw = _VideoOut(out, 64, 48, 10.0)
        if not vw.ok:
            fails.append("overlay: could not open a video writer")
            return
        for i in range(12):
            f = np.zeros((48, 64, 3), np.uint8)
            f[:, :, 2] = min(255, i * 20)
            vw.write(f)
        vw.release()
        if not out.is_file() or out.stat().st_size == 0:
            fails.append("overlay: no video written")
            return
        codec = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=codec_name,pix_fmt", "-of", "csv=p=0", str(out)],
            capture_output=True, text=True).stdout.strip()
        if not codec.startswith("h264"):
            fails.append(f"overlay: {codec!r} is not browser-playable — the review "
                         f"panel needs H.264 (cv2's mp4v default does not play)")
        elif "yuv420p" not in codec:
            fails.append(f"overlay: pix_fmt in {codec!r} is not yuv420p, which "
                         f"browsers require")
        else:
            print(f"  ok: overlay video is browser-playable ({codec})")


def _check_fitter_review_loop(base: str, fails: list) -> None:
    """fit_cei's half of the protocol: a discard must send it back to the picker.

    Stubs only the CMA-ES refine; the pick request, the review submit and the
    decision polling all go over HTTP against the real dashboard, so this covers
    the handshake the pipeline actually depends on.
    """
    from spaces.fitting import fit_cei

    with tempfile.TemporaryDirectory() as tmp:
        out_json = Path(tmp) / "ext1_ext_param" / "extrinsic.json"
        warm = out_json.parent / f"{out_json.stem}_warmstart"
        warm.mkdir(parents=True)
        init = warm / "init_extrinsic.json"
        init.write_text("{}")                      # a pose is already saved

        refines = []

        def fake_fit_single(args, input_root, episode_json, oj, *,
                            force_overlay_video=False):
            refines.append(force_overlay_video)
            Path(oj).parent.mkdir(parents=True, exist_ok=True)
            Path(oj).write_text(json.dumps({"fit_stats": {
                "iou_init": 0.1 * len(refines), "iou_final": 0.7,
                "kept_initial": False}}))
            (Path(oj).parent / "overlay.mp4").write_bytes(b"\x00" * 2048)
            return 0.7

        real = fit_cei.fit_single
        fit_cei.fit_single = fake_fit_single
        args = argparse.Namespace(
            warmstart_server=base, no_review=False, camera="ext1",
            mask_root=None, joint_source=None,
            fallback_fx=None, fallback_fy=None, fallback_cx=None, fallback_cy=None,
            fallback_hfov_deg=87.0, fallback_vfov_deg=58.0)
        result = {}

        def run():
            try:
                result["iou"] = fit_cei._warmstart_gui_fit(
                    args, Path(tmp), Path(tmp) / "ep" / "ep" / "ep.json", out_json)
            except BaseException as exc:                  # noqa: BLE001
                result["error"] = f"{type(exc).__name__}: {exc}"

        t = threading.Thread(target=run, daemon=True)
        t.start()
        try:
            def wait_review(deadline: float = 25.0):
                end = time.time() + deadline
                while time.time() < end:
                    _, snap = _get(f"{base}/api/state")
                    a = snap["pnp"]["active"]
                    if a and a["phase"] == "review" and a["decision"] is None:
                        return a
                    if "error" in result:
                        return None
                    time.sleep(0.3)
                return None

            first = wait_review()
            if first is None:
                fails.append(f"fitter: no review was submitted ({result})")
                return
            if refines != [True]:
                fails.append(f"fitter: the reviewed fit must render an overlay "
                             f"({refines})")
            # discard -> the fitter must pick again, not accept the pose
            _post(f"{base}/api/pnp/{first['id']}/decide", {"decision": "reject"})
            init.write_text("{}")                  # the operator picks a new pose
            second = wait_review()
            if second is None:
                fails.append(f"fitter: a discard did not send it back to the picker "
                             f"({result}, refines={refines})")
                return
            if len(refines) != 2:
                fails.append(f"fitter: the pose was not re-fitted after the discard "
                             f"({refines})")
            if second["attempt"] != 2:
                fails.append(f"fitter: attempt not carried over ({second})")
            _post(f"{base}/api/pnp/{second['id']}/decide", {"decision": "approve"})
            t.join(timeout=25.0)
            if result.get("error"):
                fails.append(f"fitter: raised {result['error']}")
            elif result.get("iou") != 0.7:
                fails.append(f"fitter: approve should return the fit's IoU ({result})")
            else:
                print("  ok: fitter blocks on review, re-picks on discard, returns on "
                      "approve")
        finally:
            fit_cei.fit_single = real


def main() -> int:
    fails = []
    state = DashboardState({"target": "franka_leap", "cameras": ["ext1", "ext2"],
                            "episodes": 3})
    dash = Dashboard(state, host="127.0.0.1", port=8213)
    base = dash.start().rstrip("/")
    print(f"dashboard at {base}")
    try:
        # ── 1. page + state ─────────────────────────────────────────
        code, page = _get(f"{base}/")
        if code != 200 or b"PIPELINE CONTROL" not in page:
            fails.append(f"dashboard page not served (code={code})")
        code, snap = _get(f"{base}/api/state")
        for key in ("run", "stages", "events", "pnp", "by_stage", "elapsed_s"):
            if key not in snap:
                fails.append(f"state snapshot missing {key!r}")
        if snap["pnp"]["active"] is not None:
            fails.append("a PnP request is active before any was made")
        print("  ok: page + /api/state")

        # ── 6. stage events ─────────────────────────────────────────
        state.stage_event("sam3", "epA[ext1]", "START", gpu="0")
        state.stage_event("sam3", "epA[ext1]", "OK", seconds=12.5)
        state.stage_event("render", "epA[ext1]", "FAIL(rc=1)", seconds=3.0)
        _, snap = _get(f"{base}/api/state")
        by = snap["by_stage"]
        if by.get("sam3", {}).get("ok") != 1:
            fails.append(f"sam3 ok count wrong: {by.get('sam3')}")
        if by.get("render", {}).get("fail") != 1:
            fails.append(f"render fail count wrong: {by.get('render')}")
        print("  ok: stage progress accounting")

        # ── 2/3. request a warm start ────────────────────────────────
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "ext1_warmstart"
            out.mkdir(parents=True)
            # A bogus episode path: the picker will fail to LOAD, which must not
            # break the protocol — the request still exists and still blocks.
            code, info = _post(f"{base}/api/pnp/request", {
                "episode_json": str(Path(tmp) / "ep" / "ep" / "ep.json"),
                "camera": "ext1", "output": str(out)})
            if code != 201 or "id" not in info:
                fails.append(f"request not accepted: {code} {info}")
            rid = info["id"]
            if info.get("url") != f"/pnp/{rid}/":
                fails.append(f"unexpected picker url {info.get('url')!r}")

            _, snap = _get(f"{base}/api/state")
            act = snap["pnp"]["active"]
            if not act or act["id"] != rid or act["camera"] != "ext1":
                fails.append(f"request not active for the operator: {act}")
            if snap["pnp"]["pending"] != 1:
                fails.append(f"pending count wrong: {snap['pnp']}")
            print(f"  ok: request {rid} enqueued and active")

            # ── 4. a requester blocks until the pose exists ───────────
            # The contract fit_cei relies on: it proceeds only when the request
            # reports "done" or the file exists. Neither may happen on its own.
            for _ in range(6):
                _, st = _get(f"{base}/api/pnp/{rid}")
                if st["status"] == "done":
                    fails.append("request reported done before any pose was saved")
                    break
                if (out / "init_extrinsic.json").is_file():
                    fails.append("init_extrinsic.json appeared without an operator")
                    break
                time.sleep(0.25)
            else:
                print("  ok: request stays unanswered (the pipeline would block)")

            released = threading.Event()

            def waiter():
                deadline = time.time() + 20.0
                while time.time() < deadline:
                    _, st = _get(f"{base}/api/pnp/{rid}")
                    if st["status"] == "done" or (out / "init_extrinsic.json").is_file():
                        released.set()
                        return
                    time.sleep(0.2)

            threading.Thread(target=waiter, daemon=True).start()

            # ── 5. saving the pose releases it ───────────────────────
            (out / "init_extrinsic.json").write_text(json.dumps(
                {"T_cam_in_root": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 1],
                                   [0, 0, 0, 1]]}))
            if not released.wait(timeout=10.0):
                fails.append("saving init_extrinsic.json did not release the requester")
            else:
                print("  ok: saved warm start released the requester")
            deadline = time.time() + 5.0
            status = None
            while time.time() < deadline:
                _, st = _get(f"{base}/api/pnp/{rid}")
                status = st["status"]
                if status == "done":
                    break
                time.sleep(0.2)
            if status != "done":
                fails.append(f"request not marked done (status={status})")
            _, snap = _get(f"{base}/api/state")
            if snap["pnp"]["active"] is not None:
                fails.append("request still active after being answered")
            if snap["pnp"]["answered"] != 1:
                fails.append(f"answered count wrong: {snap['pnp']}")
            print("  ok: request marked done, station returns to idle")
        # ── 7. the picker itself, mounted under /pnp/<id>/ ──────────
        _check_mounted_picker(base, fails)

        # ── 9. reachable through a path-prefixed cloud proxy ────────
        _check_proxy_safety(base, rid, fails)

        # ── 10. approve / discard review of a finished fit ──────────
        _check_review(base, fails)
        _check_fitter_review_loop(base, fails)
        _check_overlay_is_browser_playable(fails)

        # ── 8. artifact previews ────────────────────────────────────
        _check_previews(fails)
    finally:
        dash.stop()

    if fails:
        print("\n✗ FAILED:")
        for f in fails:
            print(f"  - {f}")
        return 1
    print("\n✓ dashboard protocol: progress + PnP request + blocking + hand-back")
    return 0


if __name__ == "__main__":
    sys.exit(main())
