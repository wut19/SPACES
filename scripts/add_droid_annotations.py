#!/usr/bin/env python3
"""Append the DROID post-release annotations (huggingface.co/KarlP/droid) to the CEI
episode JSONs as one ``droid_annotations`` block.

    # 0. fetch the annotation JSONs once (~415 MB, no auth needed)
    python scripts/add_droid_annotations.py --download --annotations_dir data/droid_annotations

    # 1. dry run, then apply
    python scripts/add_droid_annotations.py --raw_root data/droid
    python scripts/add_droid_annotations.py --raw_root data/droid --apply --workers 96

WHAT IS APPENDED. By default only the language annotations — the rest of the bundle is
opt-in through ``--include``:

* ``language_instructions`` (default) — the three human paraphrases per episode
  (``droid_language_annotations.json``, 75k episodes). These are the REAL per-episode
  descriptions; ``task_instruction`` (added by ``scripts/add_task_instruction.py`` from
  DROID's ``current_task``) is 87% the operator's menu prompt, so the two are not
  interchangeable and both are kept.
* ``cameras.<role>.intrinsics`` (``--include intrinsics``) — ``fx, fy, cx, cy``
  extracted from the Zed SVO headers (``intrinsics.json``). CEI-DROID metadata carries
  NO intrinsics at all — ``droid2cei`` writes ``intrinsics.available: false`` and the
  extrinsic fitter falls back to a FoV guess — so this is the first real calibration
  these episodes have.
* ``cameras.<role>.cam2base`` / ``cam2base_superset`` (opt-in) — the higher-accuracy
  extrinsics (``cam2base_extrinsics.json`` 36k, ``cam2base_extrinsic_superset.json``
  24k×2), stored as both the raw 6-vector and the 4×4 ``T_cam_in_base`` built with the
  same ``R.from_euler("xyz")`` convention ``spaces.extrinsic.cei_adapter`` uses for
  DROID's own coarse pose. Each carries its ``quality_metric``.
* ``keep_ranges`` (opt-in) — the non-idle step ranges (``keep_ranges_1_0_1.json``), for
  filtering out the long pauses. Indices are RAW TRAJECTORY STEPS, not CEI frame
  indices; map through each frame's ``action_index``.
* ``cam2cam`` (opt-in) — stored verbatim because its ``left_cam``/``right_cam`` keys
  cannot be attributed to ``ext1``/``ext2``: the file gives no serial, so a guess would
  silently mislabel a pose.

NARROWING ``--include`` LATER IS SAFE: with ``--overwrite`` an episode that no longer
has anything to say has its old block REMOVED rather than left behind, so the tree ends
up in exactly one shape instead of two.

THE JOIN IS BY EPISODE ID, TAKEN FROM THE RAW METADATA FILENAME
(``metadata_<id>.json``), which is what every annotation file is keyed by. The
name-based fallback via ``episode_id_to_path.json`` is used only when the raw episode
is missing, and only when the name is UNIQUE there — 407 of DROID's 74,795 timestamp
names are shared by two labs, and picking one would attach another lab's language and
another room's camera pose to the episode.

ROLE→SERIAL COMES FROM THE RAW METADATA, not from the annotation bundle's
``camera_serials.json``. The annotations are keyed by SERIAL while a CEI episode's
videos and masks are keyed by ROLE, so a role/serial mix-up would give ``ext1`` the
intrinsics and pose of ``ext2`` — wrong, but plausible-looking. The bundle's own
mapping is still read and compared; disagreements are reported and that camera is
skipped rather than guessed at.

WRITES BOTH THE FINAL AND THE ALIGNED JSON, for the same reason
``add_task_instruction.py`` does: ``_finalize_episode`` rebuilds the deliverable by
copying ``<intermediate>/<ep>/<inner>/aligned/<target>/<inner>.json`` over it, so a
field added only to the deliverable is reverted on the next resume.
``--final_only`` / ``--aligned_only`` override.

Dry run unless ``--apply`` (this rewrites deliverables on a shared volume). Writes are
atomic (tmp + rename) and idempotent — an episode that already carries an equal block
is left alone; ``--overwrite`` replaces one that differs. Discovery, reads and writes
all run on one thread pool: on a network mount this job is latency-bound, not
CPU-bound.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

DEFAULT_RAW_ROOTS = ["data/droid"]

HF_REPO = "https://huggingface.co/KarlP/droid/resolve/main"
SOURCE_URL = "https://huggingface.co/KarlP/droid"

# annotation kind -> file in the bundle.  `episode_id_to_path` and `camera_serials`
# are always needed (join + cross-check), the rest are selectable with --include.
FILES = {
    "episode_id_to_path": "episode_id_to_path.json",
    "camera_serials": "camera_serials.json",
    "language": "droid_language_annotations.json",
    "intrinsics": "intrinsics.json",
    "cam2base": "cam2base_extrinsics.json",
    "cam2base_superset": "cam2base_extrinsic_superset.json",
    "keep_ranges": "keep_ranges_1_0_1.json",
    "cam2cam": "cam2cam_extrinsics.json",
}
ALWAYS = ("episode_id_to_path", "camera_serials")
SELECTABLE = ("language", "intrinsics", "cam2base", "cam2base_superset",
              "keep_ranges", "cam2cam")
# Language only by default: it is the annotation these episodes actually lack a
# substitute for. The calibration files are valuable too (CEI-DROID has no intrinsics
# at all) but they are geometry, not labels, and they belong in the camera records
# rather than beside the language — so they are opt-in:
#   --include language intrinsics cam2base cam2base_superset keep_ranges
DEFAULT_INCLUDE = ("language",)

ROLES = ("wrist", "ext1", "ext2")
# keep_ranges keys are f"{recording_folderpath}--{file_path}" from the RLDS metadata,
# both absolute GCS paths into the raw DROID release.
KEEP_PREFIX = "gs://xembodiment_data/r2d2/r2d2-data-full"
KEEP_VERSION = "1.0.1"


# ── annotation bundle ────────────────────────────────────────────────────────────
def download(annotations_dir: Path, names: list, force: bool = False) -> int:
    """Fetch the annotation JSONs from the HF repo. Returns a failure count."""
    annotations_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for kind in names:
        fname = FILES[kind]
        dest = annotations_dir / fname
        if dest.is_file() and not force:
            print(f"  have  {fname} ({dest.stat().st_size / 1e6:.1f} MB)", flush=True)
            continue
        url = f"{HF_REPO}/{fname}"
        tmp = dest.with_suffix(dest.suffix + f".part{os.getpid()}")
        print(f"  fetch {fname} <- {url}", flush=True)
        try:
            with urllib.request.urlopen(url, timeout=60) as r, tmp.open("wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
            tmp.replace(dest)
            print(f"        {dest.stat().st_size / 1e6:.1f} MB", flush=True)
        except Exception as exc:  # noqa: BLE001 - report and continue
            tmp.unlink(missing_ok=True)
            print(f"  FAILED {fname}: {type(exc).__name__}: {exc}", file=sys.stderr)
            failed += 1
    return failed


def load_bundle(annotations_dir: Path, kinds: list,
                pool: cf.ThreadPoolExecutor) -> dict:
    """Load the selected annotation files (in parallel — they are 7-190 MB each)."""
    want = [k for k in kinds if (annotations_dir / FILES[k]).is_file()]
    missing = [k for k in kinds if k not in want]
    for k in missing:
        print(f"WARNING: {annotations_dir / FILES[k]} not found — '{k}' will be "
              f"omitted (run with --download)", file=sys.stderr)

    def rd(kind):
        return kind, json.loads((annotations_dir / FILES[kind]).read_text())

    out = dict(pool.map(rd, want))
    for kind in want:
        print(f"  {FILES[kind]:36s} {len(out[kind]):7d} entries", flush=True)
    return out


# ── geometry ─────────────────────────────────────────────────────────────────────
def euler_xyz_to_matrix(vec6) -> list:
    """``[x,y,z,roll,pitch,yaw]`` -> 4x4 ``T_cam_in_base``, row-major nested lists.

    Same convention as ``spaces.extrinsic.cei_adapter.euler_xyz_to_matrix``
    (scipy's ``from_euler("xyz")``: EXTRINSIC rotations about the fixed axes, i.e.
    ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``), so a pose from here is directly comparable to
    DROID's own stored extrinsic and to a fitted one.

    Written out in pure Python rather than via scipy on purpose: this script patches
    JSON on a shared mount and is run from whatever interpreter is at hand, so it
    should not need the numeric stack. ``tests/test_droid_annotations.py`` checks it
    against scipy to 1e-12 wherever scipy is importable.
    """
    x, y, z, roll, pitch, yaw = (float(v) for v in vec6)
    sr, cr = math.sin(roll), math.cos(roll)
    sp, cp = math.sin(pitch), math.cos(pitch)
    sy, cy_ = math.sin(yaw), math.cos(yaw)
    # Rz(yaw) @ Ry(pitch) @ Rx(roll)
    return [
        [cy_ * cp, cy_ * sp * sr - sy * cr, cy_ * sp * cr + sy * sr, x],
        [sy * cp, sy * sp * sr + cy_ * cr, sy * sp * cr - cy_ * sr, y],
        [-sp, cp * sr, cp * cr, z],
        [0.0, 0.0, 0.0, 1.0],
    ]


# ── per-episode annotation block ─────────────────────────────────────────────────
def camera_block(serial: str, eid: str, bundle: dict, out_size, include) -> dict:
    """Intrinsics + extrinsics for one camera, keyed in the bundle by its serial."""
    cam: dict = {"serial": serial}

    rec = (bundle.get("intrinsics") or {}).get(eid, {}).get(serial)
    if "intrinsics" in include and rec and rec.get("cameraMatrix"):
        fx, cx, fy, cy = (float(v) for v in rec["cameraMatrix"])
        w, h = int(rec.get("width") or 0), int(rec.get("height") or 0)
        intr = {"fx": fx, "fy": fy, "cx": cx, "cy": cy, "width": w, "height": h,
                "source": "zed_svo_header (intrinsics.json)"}
        if any(float(d) != 0.0 for d in rec.get("distCoeffs") or []):
            intr["distCoeffs"] = [float(d) for d in rec["distCoeffs"]]
        # The CEI videos are a plain resize of the source frame (droid2cei stretches
        # 1280x720 -> 640x480, it does not crop), so the pinhole parameters scale
        # independently in x and y. Handed over ready to use against <role>.mp4.
        if out_size and w > 0 and h > 0:
            ow, oh = out_size
            sx, sy = ow / w, oh / h
            intr["scaled_to_video"] = {
                "fx": fx * sx, "fy": fy * sy, "cx": cx * sx, "cy": cy * sy,
                "width": ow, "height": oh, "scale_x": sx, "scale_y": sy,
                "note": "source frame resized (not cropped) by droid2cei",
            }
        cam["intrinsics"] = intr

    for kind, key in (("cam2base", "cam2base"),
                      ("cam2base_superset", "cam2base_superset")):
        if kind not in include:
            continue
        entry = (bundle.get(kind) or {}).get(eid)
        if not entry or serial not in entry:
            continue
        pose = entry[serial]
        if not pose or len(pose) != 6:
            continue
        rec = {
            "pose_6d": [float(v) for v in pose],
            "T_cam_in_base": euler_xyz_to_matrix(pose),
            "root_frame": "panda_link0",
            "convention": "T_cam_in_robot_base; euler xyz (extrinsic), metres/radians",
            "from": FILES[kind],
        }
        # cam2base_extrinsics.json carries one camera and names the metadata plainly;
        # the superset holds two and prefixes each field with the serial.
        for f in ("source", "metric_type", "quality_metric"):
            v = entry.get(f) if kind == "cam2base" else entry.get(f"{serial}_{f}")
            if v is not None:
                rec[f] = v
        cam[key] = rec
    return cam


def build_block(eid: str, serials: dict, bundle: dict, out_size,
                bundle_serials_ok: bool, include=SELECTABLE) -> dict:
    """The ``droid_annotations`` value for one episode.

    ``include`` gates every optional piece explicitly rather than relying on the
    loader having skipped a file, so what lands in the JSON is decided in one place.
    """
    include = set(include)
    block = {"source": SOURCE_URL, "episode_id": eid}
    rel = (bundle.get("episode_id_to_path") or {}).get(eid)
    if rel:
        block["relative_path"] = rel

    lang = (bundle.get("language") or {}).get(eid) if "language" in include else None
    if lang:
        block["language_instructions"] = [
            lang[k] for k in ("language_instruction1", "language_instruction2",
                              "language_instruction3")
            if lang.get(k)
        ]

    cams = {}
    for role in ROLES:
        serial = serials.get(role)
        if not serial:
            continue
        cam = camera_block(serial, eid, bundle, out_size, include)
        if len(cam) > 1:  # more than just the serial
            cams[role] = cam
    if cams:
        block["cameras"] = cams
        if not bundle_serials_ok:
            block["role_serial_source"] = "raw metadata (bundle camera_serials differs)"

    if "keep_ranges" in include and "keep_ranges" in bundle and rel:
        key = f"{KEEP_PREFIX}/{rel}/recordings/MP4--{KEEP_PREFIX}/{rel}/trajectory.h5"
        ranges = bundle["keep_ranges"].get(key)
        if ranges:
            block["keep_ranges"] = {
                "version": KEEP_VERSION,
                "ranges": [[int(a), int(b)] for a, b in ranges],
                "index_space": ("raw trajectory step index (RLDS 1.0.1) — map through "
                                "each frame's action_index, not frame_index"),
                "meaning": "steps to KEEP; everything outside is idle",
            }

    c2c = (bundle.get("cam2cam") or {}).get(eid) if "cam2cam" in include else None
    if c2c:
        block["cam2cam"] = dict(c2c, note=("verbatim: the file gives no serial for "
                                          "left_cam/right_cam, so neither can be "
                                          "attributed to ext1/ext2"))

    have = {"language_instructions", "cameras", "keep_ranges", "cam2cam"} & set(block)
    block["contains"] = sorted(have)
    return block


# ── raw-side discovery ───────────────────────────────────────────────────────────
def discover_episodes(raw: Path, pool: cf.ThreadPoolExecutor) -> dict:
    """``{outer_name: inner_name}`` for a raw root, probed concurrently."""
    try:
        outers = sorted(q for q in raw.iterdir()
                        if q.is_dir() and not q.name.startswith("_"))
    except OSError:
        return {}

    def first_inner(outer: Path):
        try:
            for inner in sorted(outer.iterdir()):
                if inner.is_dir():
                    return outer.name, inner.name
        except OSError:
            pass
        return outer.name, None

    return {n: d for n, d in pool.map(first_inner, outers) if d is not None}


def read_identity(ep_dir: Path) -> dict:
    """Episode id (from the sidecar's NAME) + role->serial map (from its content)."""
    hits = sorted(glob.glob(str(ep_dir / "metadata_*.json")))
    if not hits:
        return {}
    p = Path(hits[0])
    out = {"episode_id": p.name[len("metadata_"):-len(".json")], "serials": {}}
    try:
        meta = json.loads(p.read_text())
    except Exception:  # noqa: BLE001 - the id alone is still usable
        return out
    for role in ROLES:
        s = meta.get(f"{role}_cam_serial")
        if s:
            out["serials"][role] = str(s)
    return out


def final_targets(store, raw: Path, explicit) -> set:
    if explicit:
        return set(explicit)
    return set(store.list_dirs(f"{raw}_cei_final"))


def aligned_targets(store, inter_root, ep: str, inner: str) -> set:
    """Embodiments this episode has an aligned trajectory for.

    Read per episode rather than inferred from the final tree's target list: an
    embodiment can be aligned but not yet delivered (align is phase 5, render/finalize
    phase 6), and constructing paths from the final list silently missed those. One
    readdir per episode, issued on the pool, is both exact and cheaper than a deep
    recursive glob doing the same readdirs serially.
    """
    return set(store.list_dirs(f"{inter_root}/{ep}/{inner}/aligned"))


# ── store: the CEI trees on the filesystem ───────────────────────────────────────
class LocalStore:
    """Ordinary filesystem — the mount, or a local copy of the trees."""

    def list_dirs(self, path) -> list:
        try:
            return [q.name for q in Path(path).iterdir() if q.is_dir()]
        except OSError:
            return []

    def exists(self, path) -> bool:
        return Path(path).is_file()

    def read_text(self, path) -> str:
        return Path(path).read_text()

    def write_text(self, path, text: str) -> None:
        # Atomic: a half-written 400 KB deliverable is worse than an unpatched one.
        p = Path(path)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(text)
        tmp.replace(p)


# ── writing ──────────────────────────────────────────────────────────────────────
def patch(store, path, block: "dict | None", *, overwrite: bool, apply: bool) -> str:
    """Add/replace/remove ``droid_annotations`` in one episode JSON.

    ``block is None`` means PRUNE: the episode has nothing under the current
    ``--include``, so an existing block (written by an earlier, wider run) is removed
    rather than left behind — otherwise narrowing ``--include`` would leave the tree
    half in one shape and half in another. Only ever with ``--overwrite``.

    Returns ``written`` | ``pruned`` | ``skipped`` | ``failed``.
    """
    try:
        blob = json.loads(store.read_text(path))
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED to read {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return "failed"
    have = blob.get("droid_annotations")
    if block is None:
        if have is None or not overwrite:
            return "skipped"
        if not apply:
            return "pruned"
        blob.pop("droid_annotations", None)
    else:
        if have is not None and (have == block or not overwrite):
            return "skipped"
        if not apply:
            return "written"
        blob["droid_annotations"] = block
    try:
        store.write_text(path, json.dumps(blob))
    except Exception as exc:  # noqa: BLE001
        print(f"  FAILED to write {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return "failed"
    return "pruned" if block is None else "written"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_root", nargs="+", default=DEFAULT_RAW_ROOTS,
                    help="raw DROID roots; the CEI trees are derived as "
                         "<raw_root>_cei_final and <raw_root>_cei_intermediate. "
                         "Missing roots are skipped with a warning.")
    ap.add_argument("--annotations_dir", default="data/droid_annotations",
                    help="where the KarlP/droid JSONs live (default: %(default)s)")
    ap.add_argument("--download", action="store_true",
                    help="fetch the selected annotation files from Hugging Face first "
                         "(~415 MB for all of them; existing files are kept)")
    ap.add_argument("--redownload", action="store_true",
                    help="with --download, re-fetch even files already present")
    ap.add_argument("--include", nargs="+", choices=SELECTABLE,
                    default=list(DEFAULT_INCLUDE),
                    help="annotation kinds to append (default: %(default)s; cam2cam is "
                         "opt-in because its poses cannot be attributed to a role)")
    ap.add_argument("--targets", nargs="*", default=None,
                    help="only these embodiments (default: every one present)")
    ap.add_argument("--final_only", action="store_true",
                    help="patch only the deliverable (NOT durable: finalize re-copies "
                         "the aligned JSON over it on the next resume)")
    ap.add_argument("--aligned_only", action="store_true",
                    help="patch only the aligned source (durable, but existing "
                         "deliverables keep the old content until re-finalized)")
    ap.add_argument("--video_size", default="640x480",
                    help="delivered video size, for intrinsics.scaled_to_video "
                         "(default: %(default)s, droid2cei's default; 'none' to omit)")
    ap.add_argument("--name_fallback", action="store_true",
                    help="when a raw episode is missing, resolve the id from "
                         "episode_id_to_path.json by timestamp name — only when that "
                         "name is unique in DROID (407 names are not)")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing droid_annotations block that differs")
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SPACES_ANNOT_WORKERS", "64")),
                    help="threads for discovery, reads and writes; latency-bound on a "
                         "network mount, so more helps past the core count. "
                         "$SPACES_ANNOT_WORKERS also sets it.")
    ap.add_argument("--limit", type=int, default=0,
                    help="patch at most N episodes per root (0 = all); for a smoke test")
    ap.add_argument("--apply", action="store_true",
                    help="actually write (without this it is a dry run)")
    a = ap.parse_args()
    if a.final_only and a.aligned_only:
        print("FATAL: --final_only and --aligned_only are mutually exclusive",
              file=sys.stderr)
        return 1

    out_size = None
    if a.video_size and a.video_size.lower() not in ("none", "0"):
        try:
            w, h = (int(v) for v in a.video_size.lower().split("x"))
            out_size = (w, h)
        except Exception:
            print(f"FATAL: --video_size {a.video_size!r} is not WxH", file=sys.stderr)
            return 1

    annotations_dir = Path(a.annotations_dir).expanduser()
    kinds = list(ALWAYS) + [k for k in a.include if k not in ALWAYS]

    store = LocalStore()

    t0 = time.monotonic()
    pool = cf.ThreadPoolExecutor(max_workers=a.workers)
    print(f"workers: {a.workers}   annotations: {annotations_dir}   "
          f"include: {' '.join(a.include)}", flush=True)
    try:
        if a.download:
            if download(annotations_dir, kinds, force=a.redownload):
                print("FATAL: some annotation files could not be fetched",
                      file=sys.stderr)
                return 1
        bundle = load_bundle(annotations_dir, kinds, pool)
        if not bundle:
            print(f"FATAL: no annotation files in {annotations_dir} — run with "
                  f"--download", file=sys.stderr)
            return 1

        # A raw root supplies the episode ID (and, for the camera kinds, the
        # role->serial map).
        roots = []
        for r in [Path(r) for r in a.raw_root]:
            if r.is_dir():
                roots.append(r)
            else:
                print(f"WARNING: {r} is not a directory — skipped", file=sys.stderr)
        if not roots:
            print("FATAL: none of the given raw roots exist", file=sys.stderr)
            return 1

        # ── 1. discover episodes ────────────────────────────────────────────
        per_root = {}
        for raw in roots:
            per_root[raw] = discover_episodes(raw, pool)
            print(f"  {str(raw):28s} {len(per_root[raw]):6d} episode(s)", flush=True)

        # ── 2. identity of every episode: id + role->serial ─────────────────
        # One read of the small metadata sidecar gives both.
        by_name = None
        if a.name_fallback:
            by_name = {}
            for eid, p in (bundle.get("episode_id_to_path") or {}).items():
                by_name.setdefault(p.rstrip("/").split("/")[-1], []).append(eid)
        need_serials = any(k in a.include for k in
                           ("intrinsics", "cam2base", "cam2base_superset"))

        def identity(w):
            raw, ep, inner = w
            return read_identity(raw / ep / inner)

        jobs = [(raw, ep, inner)
                for raw, eps in per_root.items() for ep, inner in eps.items()]
        ident, no_id, serial_mismatch, no_serials = {}, [], [], []
        bundle_serials = bundle.get("camera_serials") or {}
        for (raw, ep, inner), got in zip(jobs, pool.map(identity, jobs)):
            eid = got.get("episode_id")
            serials = got.get("serials") or {}
            if not eid and by_name is not None:
                cands = by_name.get(inner) or []
                if len(cands) == 1:
                    eid = cands[0]
            if not eid:
                no_id.append(f"{raw.name}/{ep}")
                continue
            ref = bundle_serials.get(eid) or {}
            ok = True
            if not serials and ref and need_serials:
                # No raw sidecar content (name-resolved episode): the bundle's map is
                # the only one available. Recorded as such in the block.
                serials = {r: str(ref[f"{r}_cam_serial"]) for r in ROLES
                           if ref.get(f"{r}_cam_serial")}
                ok = False
            elif ref and serials:
                for role in ROLES:
                    rs = ref.get(f"{role}_cam_serial")
                    if role in serials and rs is not None and str(rs) != serials[role]:
                        ok = False
                if not ok:
                    serial_mismatch.append(f"{raw.name}/{ep}")
            if not serials and need_serials:
                no_serials.append(f"{raw.name}/{ep}")
            ident[(raw, ep)] = (eid, serials, ok)
        print(f"  episode ids: {len(ident)} resolved of {len(jobs)}"
              f"{f', {len(no_id)} unresolved' if no_id else ''}"
              f"{f', {len(serial_mismatch)} serial-map mismatch' if serial_mismatch else ''}"
              f"   [{time.monotonic() - t0:.1f}s]", flush=True)

        # ── 3. build one block per episode ──────────────────────────────────
        blocks, coverage, empty = {}, {}, []
        for key, (eid, serials, ok) in ident.items():
            block = build_block(eid, serials, bundle, out_size, ok, a.include)
            for c in block["contains"]:
                coverage[c] = coverage.get(c, 0) + 1
            for role, cam in (block.get("cameras") or {}).items():
                for f in ("intrinsics", "cam2base", "cam2base_superset"):
                    if f in cam:
                        coverage[f"{role}.{f}"] = coverage.get(f"{role}.{f}", 0) + 1
            if not block["contains"]:
                # Nothing to add. With --overwrite it still gets a destination, with
                # block None, so a block left by an earlier wider --include is pruned
                # rather than left behind in a shape this run no longer produces.
                empty.append(f"{key[0].name}/{key[1]}")
                if a.overwrite:
                    blocks[key] = None
                continue
            blocks[key] = block
        n_real = sum(1 for v in blocks.values() if v is not None)
        print(f"  annotated: {n_real} episode(s) have at least one annotation"
              f"{f', {len(empty)} have none' if empty else ''}"
              f"{f' ({len(blocks) - n_real} to prune)' if len(blocks) > n_real else ''}",
              flush=True)
        for k in sorted(coverage):
            print(f"      {k:28s} {coverage[k]:6d}")
        if a.limit:
            keep = {}
            per = {}
            for key in sorted(blocks, key=lambda k: (str(k[0]), k[1])):
                per[key[0]] = per.get(key[0], 0) + 1
                if per[key[0]] <= a.limit:
                    keep[key] = blocks[key]
            print(f"  --limit {a.limit}: {len(keep)} of {len(blocks)} episode(s) kept",
                  flush=True)
            blocks = keep

        # ── 4. construct destinations, check existence concurrently ──────────
        candidates = []
        for raw, eps in per_root.items():
            final_root = f"{raw}_cei_final"
            inter_root = f"{raw}_cei_intermediate"
            live = [(ep, inner) for ep, inner in eps.items() if (raw, ep) in blocks]
            tgts_final = sorted(final_targets(store, raw, a.targets))
            if not a.aligned_only:
                for tgt in tgts_final:
                    for ep, inner in live:
                        candidates.append((raw, ep, f"{final_root}/{tgt}/{ep}/"
                                                    f"{inner}/{inner}.json"))
            if not a.final_only:
                al = pool.map(lambda w: aligned_targets(store, inter_root, w[0],
                                                        w[1]), live)
                for (ep, inner), tgts in zip(live, al):
                    if a.targets:
                        tgts = tgts & set(a.targets)
                    for tgt in sorted(tgts):
                        candidates.append((raw, ep, f"{inter_root}/{ep}/{inner}/"
                                                    f"aligned/{tgt}/{inner}.json"))
        dests = [(raw, ep, pth) for (raw, ep, pth), ok
                 in zip(candidates, pool.map(lambda c: store.exists(c[2]), candidates))
                 if ok]
        print(f"  destinations: {len(dests)} present of {len(candidates)} candidate(s)"
              f"   [{time.monotonic() - t0:.1f}s]", flush=True)

        # ── 5. patch everything from one pool ───────────────────────────────
        work = [(pth, blocks[(raw, ep)]) for raw, ep, pth in dests]
        totals = {"written": 0, "pruned": 0, "skipped": 0, "failed": 0}
        done = 0
        for out in pool.map(lambda w: patch(store, w[0], w[1], overwrite=a.overwrite,
                                            apply=a.apply), work):
            totals[out] += 1
            done += 1
            if done % 5000 == 0:
                el = time.monotonic() - t0
                print(f"  ... {done}/{len(work)}  {done / max(el, 1e-9) * 60:.0f}/min",
                      flush=True)
    finally:
        pool.shutdown(wait=True)

    el = time.monotonic() - t0
    print(f"\ntotal: {totals['written']} written, "
          f"{totals['pruned']} pruned (nothing under --include), "
          f"{totals['skipped']} already current, "
          f"{totals['failed']} failed   in {el / 60:.1f} min")
    if no_id:
        print(f"{len(no_id)} episode(s) had no resolvable episode id, e.g. "
              f"{', '.join(no_id[:5])}"
              f"{'' if a.name_fallback else '  (try --name_fallback)'}")
    if serial_mismatch:
        print(f"{len(serial_mismatch)} episode(s): the raw metadata's role->serial map "
              f"disagrees with camera_serials.json — the RAW map was used, e.g. "
              f"{', '.join(serial_mismatch[:5])}")
    if no_serials:
        print(f"{len(no_serials)} episode(s) had no role->serial map, so no per-camera "
              f"intrinsics/extrinsics were attached, e.g. {', '.join(no_serials[:5])}")
    if empty:
        print(f"{len(empty)} episode(s) are in none of the annotation files, e.g. "
              f"{', '.join(empty[:5])}")
    if not a.apply:
        print("\nDRY RUN — nothing written. Re-run with --apply.")
    return 1 if totals["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
