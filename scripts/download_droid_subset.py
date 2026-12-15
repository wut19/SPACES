#!/usr/bin/env python3
"""Download a DROID subset containing ONLY the files SPACES actually reads.

Per episode ``spaces.dataset.droid2cei`` opens exactly four things:

  * ``metadata_*.json``                         -- camera serials + mp4 paths
  * ``trajectory.h5``                           -- 3 keys: joint_positions,
                                                   gripper_position, control/step_start
  * ``recordings/MP4/<serial>.mp4`` x3          -- mono 1280x720 wrist/ext1/ext2
  * ``recordings/MP4/<serial>_timestamps.json`` x3

Everything else in ``droid_raw`` is skipped: ``recordings/SVO/*.svo``,
``*-stereo.mp4``, ``trajectory_im128.h5``, ``trajectory_im84.h5``,
``goal_*.npy``.  That is ~24.5 MB/episode instead of ~114 MB/episode (21.6% of
the 8.53 TB bucket).

Two quirks of the public bucket this script handles:

1. ``*_timestamps.json`` is only published for ~5% of episodes, yet droid2cei
   hard-requires it.  The identical data lives in ``trajectory.h5`` under
   ``observation/timestamp/cameras/<serial>_frame_received`` (verified
   bit-exact against published sidecars), so the sidecar is synthesised
   locally when absent -- or when the published one is EMPTY, which happens: the
   bucket ships some as a 2-byte "[]", which droid2cei rejects outright.  No
   extra bytes are downloaded.
2. The bucket is laid out ``<lab>/<split>/<date>/<episode>/`` but
   ``spaces.pipeline.stream.discover_raw_episodes`` requires exactly
   ``<root>/<outer>/<inner>/trajectory.h5``.  Episodes are written as
   ``<root>/<name with ':' -> '_'>/<name>/`` to match, which is the same shape
   as the reference episodes already in ``data/droid``.

Re-running is idempotent and resumes: destination names are derived purely from
the bucket path (never from what is already on disk), and a file already present
at its expected byte size is skipped.

Usage:
    python scripts/download_droid_subset.py --num_episodes 1000 --dry_run
    python scripts/download_droid_subset.py --num_episodes 1000
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures as cf
import json
import random
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

BUCKET = "gresearch"
PREFIX = "robotics/droid_raw/1.0.1/"
LIST_API = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
GET_URL = f"https://storage.googleapis.com/{BUCKET}/"

CAMERA_SERIAL_KEYS = ("wrist_cam_serial", "ext1_cam_serial", "ext2_cam_serial")
TS_H5_FIELDS = ("frame_received", "read_end", "estimated_capture")


# ────────────────────────────────────────────────────────────────────
# Bucket listing
# ────────────────────────────────────────────────────────────────────

def _get_json(url: str, attempts: int = 6, timeout: int = 120) -> dict:
    last: Exception | None = None
    for a in range(attempts):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.load(r)
        except Exception as exc:  # noqa: BLE001 - transient GCS/network errors
            last = exc
            time.sleep(min(2 * (a + 1), 15))
    raise RuntimeError(f"listing failed: {url}") from last


def _page(prefix: str, token: str | None = None) -> dict:
    q = {"prefix": prefix, "maxResults": 1000, "fields": "items(name,size),nextPageToken"}
    if token:
        q["pageToken"] = token
    return _get_json(f"{LIST_API}?{urllib.parse.urlencode(q)}")


def _labs() -> list[str]:
    q = {"prefix": PREFIX, "delimiter": "/"}
    return _get_json(f"{LIST_API}?{urllib.parse.urlencode(q)}")["prefixes"]


def _scan_lab(lab: str) -> dict[str, dict]:
    """Index one lab: episode dir -> the needed objects and their sizes."""
    eps: dict[str, dict] = collections.defaultdict(
        lambda: {"meta": None, "traj": None, "mono": [], "ts": []}
    )
    token = None
    while True:
        d = _page(lab, token)
        for item in d.get("items", []):
            name = item["name"]
            base = name.rsplit("/", 1)[-1]
            size = int(item["size"])
            ep = name.split("/recordings/")[0] if "/recordings/" in name else name.rsplit("/", 1)[0]
            rec = eps[ep]
            if base == "trajectory.h5":
                rec["traj"] = [name, size]
            elif base.startswith("metadata_") and base.endswith(".json"):
                rec["meta"] = [name, size]
            elif base.endswith("_timestamps.json"):
                rec["ts"].append([name, size])
            elif base.endswith("-stereo.mp4") or base.endswith(".svo") or base.startswith("trajectory"):
                continue  # never needed
            elif base.endswith(".mp4"):
                rec["mono"].append([name, size])
        token = d.get("nextPageToken")
        if not token:
            break
    # droid2cei needs metadata + trajectory + 3 mono videos to succeed at all.
    return {k: v for k, v in eps.items() if v["meta"] and v["traj"] and len(v["mono"]) >= 3}


def build_index(cache: Path, refresh: bool = False) -> dict[str, dict]:
    if cache.is_file() and not refresh:
        print(f"[index] using cache {cache}", flush=True)
        return json.loads(cache.read_text())
    print("[index] scanning gs://gresearch/robotics/droid_raw/1.0.1 (~3 min)…", flush=True)
    t0 = time.time()
    index: dict[str, dict] = {}
    labs = _labs()
    with cf.ThreadPoolExecutor(min(13, len(labs))) as ex:
        for part in ex.map(_scan_lab, labs):
            index.update(part)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(index))
    print(f"[index] {len(index)} complete episodes in {time.time() - t0:.0f}s -> {cache}", flush=True)
    return index


# ────────────────────────────────────────────────────────────────────
# Selection
# ────────────────────────────────────────────────────────────────────

def lab_of(ep: str) -> str:
    return ep.split(PREFIX, 1)[1].split("/")[0]


def date_of(ep: str) -> str:
    parts = ep.split(PREFIX, 1)[1].split("/")
    return parts[2] if len(parts) > 2 else ""


def needed_bytes(rec: dict) -> int:
    return (rec["meta"][1] + rec["traj"][1]
            + sum(s for _, s in rec["mono"][:3])
            + sum(s for _, s in rec["ts"][:3]))


def episodes_present(roots: list[str] | None) -> set[str]:
    """Episode names already downloaded under any of ``roots`` (``<outer>/<inner>``)."""
    names: set[str] = set()
    for r in roots or []:
        base = Path(r)
        if not base.is_dir():
            continue
        for d in base.glob("*/*"):
            if d.is_dir():
                names.add(d.name)                     # inner, as recorded
                names.add(d.name.replace(":", "_"))   # destination spelling
                names.add(d.parent.name)              # the outer dir itself
    return names


def select(index: dict[str, dict], n: int, split: str, seed: int,
           labs: list[str] | None, exclude: set[str] | None = None) -> list[str]:
    """Stratify evenly across labs, then round-robin over dates within a lab.

    Even-per-lab allocation maximises building/scene diversity: TRI alone holds
    18k success episodes and would dominate a uniform random draw.

    ``exclude`` drops episodes (by name) that a previous batch already fetched.
    Selection is otherwise prefix-stable in ``n`` for a given seed, so without it
    a second batch would re-pick the first batch's episodes and download them
    again; excluding BEFORE stratifying also keeps the new batch evenly spread
    across labs rather than merely appended.
    """
    pool = list(index)
    if exclude:
        # Compare DESTINATION names on both sides. An episode already held as
        # "X:Y" occupies the directory "X_Y", so a candidate literally named
        # "X_Y" is a collision even though the bucket names differ -- comparing
        # raw names let 17 such pairs through across three batches.
        excl = {x.replace(":", "_") for x in exclude}
        pool = [e for e in pool if e.rsplit("/", 1)[-1].replace(":", "_") not in excl]

    # The destination is <root>/<outer>/<inner>, derived from the episode name
    # alone -- but the name is a wall-clock timestamp, and two LABS occasionally
    # record in the same second (76 such names across the success split, 152
    # episodes). Those would share one directory: one episode's metadata beside
    # another's videos, whose camera serials do not match, i.e. a silently
    # corrupt episode rather than a loud failure. Keep one episode per name.
    seen: dict[str, str] = {}
    ambiguous = 0
    for e in sorted(pool):
        # Key on the DESTINATION name, not the bucket name. The destination maps
        # ':' -> '_' and DROID uses both spellings, so "Fri_Apr__7_13:52:30_2023"
        # and "Fri_Apr__7_13_52_30_2023" are DIFFERENT episodes that would land in
        # ONE directory. Keying on the raw name let such a pair through.
        name = e.rsplit("/", 1)[-1].replace(":", "_")
        if name in seen:
            ambiguous += 1
            continue
        seen[name] = e
    if ambiguous:
        print(f"[select] {ambiguous} episode(s) share a name with another lab's "
              f"episode and are skipped (destination would collide)")
        pool = list(seen.values())
    if split != "both":
        pool = [e for e in pool if f"/{split}/" in e]
    if labs:
        want = {l.lower() for l in labs}
        pool = [e for e in pool if lab_of(e).lower() in want]
    if not pool:
        raise SystemExit("no episodes match the requested split/labs")

    by_lab: dict[str, dict[str, list[str]]] = collections.defaultdict(
        lambda: collections.defaultdict(list))
    for ep in pool:
        by_lab[lab_of(ep)][date_of(ep)].append(ep)

    rng = random.Random(seed)
    queues: dict[str, list[str]] = {}
    for lab, dates in by_lab.items():
        date_keys = sorted(dates)
        for d in date_keys:
            dates[d].sort()
            rng.shuffle(dates[d])
        order: list[str] = []
        cursors = {d: 0 for d in date_keys}
        total = sum(len(v) for v in dates.values())
        while len(order) < total:
            for d in date_keys:
                if cursors[d] < len(dates[d]):
                    order.append(dates[d][cursors[d]])
                    cursors[d] += 1
        queues[lab] = order

    chosen: list[str] = []
    lab_keys = sorted(queues)
    cursors = {l: 0 for l in lab_keys}
    while len(chosen) < n:
        progressed = False
        for lab in lab_keys:
            if len(chosen) >= n:
                break
            c = cursors[lab]
            if c < len(queues[lab]):
                chosen.append(queues[lab][c])
                cursors[lab] = c + 1
                progressed = True
        if not progressed:
            break  # pool exhausted
    return chosen


# ────────────────────────────────────────────────────────────────────
# Layout (deterministic -> resumable)
# ────────────────────────────────────────────────────────────────────

def plan_layout(chosen: list[str], root: Path) -> list[tuple[str, Path]]:
    """Map each bucket episode to <root>/<outer>/<inner>/.

    outer == inner with ':' -> '_', matching the reference episodes already in
    data/droid. Episode folder names are wall-clock stamps that can repeat
    across labs, so any collision *within the selection* is broken with a
    '__<LAB>' suffix. Names depend only on the bucket paths, so re-running the
    same selection reproduces the same destinations and resumes in place.
    """
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for ep in chosen:
        groups[ep.rsplit("/", 1)[-1].replace(":", "_")].append(ep)

    out: list[tuple[str, Path]] = []
    for base, eps in groups.items():
        if len(eps) == 1:
            out.append((eps[0], root / base / eps[0].rsplit("/", 1)[-1]))
            continue
        seen: collections.Counter = collections.Counter()
        for ep in sorted(eps):  # sorted -> stable across runs
            cand = f"{base}__{lab_of(ep)}"
            seen[cand] += 1
            if seen[cand] > 1:
                cand = f"{cand}_{seen[cand]}"
            out.append((ep, root / cand / ep.rsplit("/", 1)[-1]))
    return sorted(out, key=lambda t: t[1].as_posix())


# ────────────────────────────────────────────────────────────────────
# Download
# ────────────────────────────────────────────────────────────────────

class Progress:
    def __init__(self, total_bytes: int, total_files: int) -> None:
        self.total = total_bytes
        self.total_files = total_files
        self.done_bytes = 0
        self.skipped_bytes = 0
        self.files = 0
        self.t0 = time.time()
        self._lock = threading.Lock()

    def add(self, got: int, skipped: int) -> None:
        with self._lock:
            self.done_bytes += got
            self.skipped_bytes += skipped
            self.files += 1
            if self.files % 200 == 0 or self.files == self.total_files:
                el = time.time() - self.t0
                rate = self.done_bytes / el if el else 0
                left = max(self.total - self.done_bytes - self.skipped_bytes, 0)
                eta = left / rate / 60 if rate > 0 else 0
                print(f"  files {self.files}/{self.total_files}  "
                      f"got {human(self.done_bytes)}  skip {human(self.skipped_bytes)}  "
                      f"{human(rate)}/s  eta {eta:.1f} min", flush=True)


RANGE_THRESHOLD = 24 << 20   # split files larger than this
RANGE_CHUNK = 8 << 20        # into chunks of this size
RANGE_WORKERS = 16           # fetched this many at a time


def _download_whole(url: str, tmp: Path) -> int:
    with urllib.request.urlopen(url, timeout=600) as r, tmp.open("wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    return tmp.stat().st_size


def _download_ranged(url: str, tmp: Path, size: int) -> int:
    """Fetch one object as parallel byte ranges.

    GCS throttles per connection (~0.4 MB/s here), so a single large mp4 at the
    tail of a run becomes a multi-minute straggler. Splitting it across ranges
    recovers full bandwidth for that one file.
    """
    with tmp.open("wb") as f:          # preallocate so threads can seek
        f.truncate(size)
    spans = [(s, min(s + RANGE_CHUNK, size) - 1) for s in range(0, size, RANGE_CHUNK)]

    def one(span: tuple[int, int]) -> int:
        start, end = span
        req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=300) as r:
                    if r.status != 206:
                        raise OSError(f"range ignored (status {r.status})")
                    buf = r.read()
                if len(buf) != end - start + 1:
                    raise OSError(f"short range {start}-{end}: {len(buf)}")
                with tmp.open("r+b") as f:
                    f.seek(start)
                    f.write(buf)
                return len(buf)
            except Exception:
                if attempt == 3:
                    raise
                time.sleep(2 * (attempt + 1))
        return 0

    with cf.ThreadPoolExecutor(min(RANGE_WORKERS, len(spans))) as ex:
        for _ in ex.map(one, spans):
            pass
    return tmp.stat().st_size


def fetch(obj: str, dest: Path, size: int, prog: Progress, attempts: int = 5) -> tuple[int, str | None]:
    """Download one object unless already present at the right size. Atomic."""
    if dest.is_file() and dest.stat().st_size == size:
        prog.add(0, size)
        return 0, None
    dest.parent.mkdir(parents=True, exist_ok=True)
    url = GET_URL + urllib.parse.quote(obj, safe="/")
    tmp = dest.with_name(dest.name + ".part")
    last = ""
    for a in range(attempts):
        try:
            if size > RANGE_THRESHOLD:
                got = _download_ranged(url, tmp, size)
            else:
                got = _download_whole(url, tmp)
            if size and got != size:
                raise OSError(f"size mismatch: got {got}, expected {size}")
            tmp.replace(dest)
            prog.add(got, 0)
            return got, None
        except Exception as exc:  # noqa: BLE001 - retry transient failures
            last = f"{type(exc).__name__}: {exc}"
            tmp.unlink(missing_ok=True)
            if a + 1 < attempts:
                time.sleep(min(2 * (a + 1), 20))
    prog.add(0, 0)
    return 0, f"{obj}: {last}"


def sidecar_usable(path: Path) -> bool:
    """Is this ``*_timestamps.json`` actually usable by droid2cei?

    The bucket publishes some sidecars EMPTY -- a 2-byte ``[]`` -- so mere
    existence is not enough. droid2cei rejects those ("Invalid timestamp JSON")
    and the episode dies at conversion, thousands of files into a pipeline run,
    with no hint that the input was junk on arrival.
    """
    try:
        v = json.loads(path.read_text())
    except Exception:
        return False
    arr = v if isinstance(v, list) else next(
        (x for x in v.values() if isinstance(x, list)), None) if isinstance(v, dict) else None
    return arr is not None and len(arr) >= 2


def synth_timestamps(ep_dir: Path) -> int:
    """Write recordings/MP4/<serial>_timestamps.json from trajectory.h5.

    The bucket omits these sidecars for ~95% of episodes, but
    observation/timestamp/cameras/<serial>_frame_received holds the identical
    millisecond stamps. droid2cei truncates to min(len(times), len(frames)), so
    writing the full array reproduces the published sidecar exactly.
    """
    import h5py  # local import: only needed after a successful download

    metas = sorted(ep_dir.glob("metadata_*.json"))
    if not metas:
        raise FileNotFoundError(f"no metadata_*.json in {ep_dir}")
    meta = json.loads(metas[0].read_text())
    written = 0
    with h5py.File(ep_dir / "trajectory.h5", "r") as f:
        for key in CAMERA_SERIAL_KEYS:
            serial = str(meta.get(key, "")).strip()
            if not serial:
                raise KeyError(f"{metas[0].name} has no {key}")
            out = ep_dir / "recordings" / "MP4" / f"{serial}_timestamps.json"
            if sidecar_usable(out):
                continue          # a real published sidecar: leave it alone
            arr = None
            for field in TS_H5_FIELDS:
                k = f"observation/timestamp/cameras/{serial}_{field}"
                if k in f:
                    arr = f[k][()]
                    break
            if arr is None:
                raise KeyError(f"no camera timestamps for serial {serial}")
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps([int(v) for v in arr]))
            written += 1
    return written


def small_jobs(dest: Path, rec: dict) -> list[tuple[str, Path, int]]:
    """Phase 1: the two small files needed to learn which cameras this episode used."""
    return [
        (rec["meta"][0], dest / rec["meta"][0].rsplit("/", 1)[-1], rec["meta"][1]),
        (rec["traj"][0], dest / "trajectory.h5", rec["traj"][1]),
    ]


def episode_serials(dest: Path) -> list[str]:
    """The 3 camera serials droid2cei will look for, straight from metadata."""
    metas = sorted(dest.glob("metadata_*.json"))
    if not metas:
        raise FileNotFoundError(f"no metadata_*.json in {dest}")
    meta = json.loads(metas[0].read_text())
    serials = []
    for key in CAMERA_SERIAL_KEYS:
        s = str(meta.get(key, "")).strip()
        if not s:
            raise KeyError(f"{metas[0].name} has no {key}")
        serials.append(s)
    return serials


def video_jobs(dest: Path, rec: dict, serials: list[str]) -> tuple[list[tuple[str, Path, int]], list[str]]:
    """Phase 2: fetch exactly the mp4s (and published sidecars) metadata names.

    Some episodes recorded more than three cameras -- 65 in the bucket carry six
    mono mp4s -- so taking "the first three" silently grabs videos the episode's
    own metadata does not reference, and droid2cei then fails looking for the
    serials it does. Resolve by serial instead.
    """
    by_serial = {obj.rsplit("/", 1)[-1][:-4]: (obj, size) for obj, size in rec["mono"]}
    ts_by_serial = {obj.rsplit("/", 1)[-1].replace("_timestamps.json", ""): (obj, size)
                    for obj, size in rec["ts"]}
    jobs: list[tuple[str, Path, int]] = []
    missing: list[str] = []
    for s in serials:
        if s in by_serial:
            obj, size = by_serial[s]
            jobs.append((obj, dest / "recordings" / "MP4" / f"{s}.mp4", size))
        else:
            missing.append(s)
        if s in ts_by_serial:
            obj, size = ts_by_serial[s]
            jobs.append((obj, dest / "recordings" / "MP4" / f"{s}_timestamps.json", size))
    return jobs, missing


def prune_extra_videos(dest: Path, serials: list[str]) -> int:
    """Delete mp4s/sidecars for cameras this episode does not use.

    Deliberately conservative: only files whose name is exactly ``<digits>.mp4``
    or ``<digits>_timestamps.json`` are eligible, so ``*-stereo.mp4`` or anything
    else a directory happens to hold is never touched. Used to clear leftovers
    from a run that picked cameras by listing order instead of by metadata.
    """
    keep = set(serials)
    removed = 0
    mp4dir = dest / "recordings" / "MP4"
    if not mp4dir.is_dir():
        return 0
    for p in list(mp4dir.glob("*.mp4")) + list(mp4dir.glob("*_timestamps.json")):
        if p.name.endswith(".mp4"):
            serial = p.name[:-4]
        else:
            serial = p.name[: -len("_timestamps.json")]
        if not serial.isdigit():
            continue  # not a plain per-camera file; leave it alone
        if serial not in keep:
            p.unlink()
            removed += 1
    return removed


# ────────────────────────────────────────────────────────────────────
# CLI
# ────────────────────────────────────────────────────────────────────

def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1000:
            return f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} PB"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                               formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--num_episodes", type=int, default=1000)
    p.add_argument("--root", default="data/droid", help="Destination raw-DROID root.")
    p.add_argument("--split", choices=["success", "failure", "both"], default="success")
    p.add_argument("--labs", nargs="*", default=None, help="Restrict to these labs.")
    p.add_argument("--only_names", nargs="*", default=None,
                   help="Download EXACTLY the episodes named in these files (JSON array "
                        "or one per line), ignoring --num_episodes/--seed/--labs. For "
                        "recovering a known-missing set: re-deriving a selection that "
                        "contains them is unreliable, because the pool depends on which "
                        "roots still exist on disk.")
    p.add_argument("--exclude_names", nargs="*", default=None,
                   help="Files listing episode names (JSON array or one per line) to "
                        "exclude. Use when a previous batch is no longer on this disk -- "
                        "e.g. it was uploaded elsewhere and deleted -- so --exclude_root "
                        "cannot see it. Selection is reproducible from --seed, so the "
                        "list can be regenerated exactly.")
    p.add_argument("--exclude_root", nargs="*", default=None,
                   help="Do not select episodes already downloaded under these roots "
                        "(e.g. a previous batch's --root). Selection is prefix-stable "
                        "for a given seed, so without this a second batch re-picks the "
                        "first batch's episodes.")
    p.add_argument("--seed", type=int, default=0, help="Selection seed (reproducible).")
    p.add_argument("--workers", type=int, default=48, help="Parallel file downloads.")
    p.add_argument("--cache", default="data/.droid_bucket_index.json")
    p.add_argument("--refresh_index", action="store_true")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    root = Path(args.root).expanduser().resolve()

    # Fail before transferring 31 GB: the timestamp sidecars are synthesised from
    # trajectory.h5, so h5py is required. Note that a non-interactive shell does
    # not activate conda, so a detached run can silently land on a bare
    # interpreter -- use the project env explicitly:
    #   ~/miniconda3/envs/SPACES/bin/python scripts/download_droid_subset.py …
    if not args.dry_run:
        try:
            import h5py  # noqa: F401
        except ModuleNotFoundError:
            print(f"error: h5py is required but missing from {sys.executable}.\n"
                  "       Run this with the SPACES environment's interpreter, e.g.\n"
                  "       ~/miniconda3/envs/SPACES/bin/python scripts/download_droid_subset.py …",
                  file=sys.stderr)
            return 2

    index = build_index(Path(args.cache).expanduser().resolve(), args.refresh_index)

    skip = episodes_present(args.exclude_root)
    if skip:
        print(f"[select] excluding {len(skip)} episode(s) already under "
              f"{', '.join(args.exclude_root)}")
    for f in (args.exclude_names or []):
        txt = Path(f).read_text().strip()
        names = (json.loads(txt) if txt.startswith("[")
                 else [ln.strip() for ln in txt.splitlines() if ln.strip()])
        # Both spellings: DROID names appear with ':' and '_', and the destination
        # maps ':' -> '_', so excluding one spelling alone would let the other
        # through and collide on disk.
        add = {str(n) for n in names} | {str(n).replace(":", "_") for n in names}
        print(f"[select] excluding {len(names)} episode(s) named in {f}")
        skip |= add
    if args.only_names:
        # Fetch EXACTLY these episodes. Needed for recovery: re-deriving a selection
        # that happens to contain them is what downloaded 1,025 wrong episodes once,
        # because the pool depends on which roots still exist on disk.
        want: set[str] = set()
        for f in args.only_names:
            txt = Path(f).read_text().strip()
            ns = (json.loads(txt) if txt.startswith("[")
                  else [ln.strip() for ln in txt.splitlines() if ln.strip()])
            want |= {str(n).replace(":", "_") for n in ns}
        pool = [e for e in index
                if (args.split == "both" or f"/{args.split}/" in e)
                and e.rsplit("/", 1)[-1].replace(":", "_") in want]
        seen: dict[str, str] = {}
        for e in sorted(pool):                      # deterministic pick per name
            seen.setdefault(e.rsplit("/", 1)[-1].replace(":", "_"), e)
        chosen = [seen[k] for k in sorted(seen)]
        missing = want - set(seen)
        print(f"[select] --only_names: {len(want)} requested, {len(chosen)} found in the "
              f"bucket index" + (f", {len(missing)} NOT FOUND" if missing else ""))
        for m in sorted(missing)[:5]:
            print(f"[select]   not in index: {m}")
        if skip:
            overlap = {k for k in seen if k in {x.replace(":", "_") for x in skip}}
            if overlap:
                print(f"[select] {len(overlap)} requested episode(s) are also excluded "
                      f"by --exclude_*; --only_names wins (they were asked for "
                      f"explicitly)")
    else:
        chosen = select(index, args.num_episodes, args.split, args.seed, args.labs, skip)
    layout = plan_layout(chosen, root)
    total = sum(needed_bytes(index[ep]) for ep in chosen)
    per_lab = collections.Counter(lab_of(e) for e in chosen)
    lab_days = len({(lab_of(e), date_of(e)) for e in chosen})
    published_ts = sum(1 for e in chosen if len(index[e]["ts"]) >= 3)

    print(f"\nselected {len(chosen)} episodes  ({args.split})")
    print(f"  download size    : {human(total)}   mean {human(total / max(len(chosen), 1))}/episode")
    print(f"  labs             : {len(per_lab)}  {dict(sorted(per_lab.items()))}")
    print(f"  distinct lab-days: {lab_days}")
    print(f"  sidecars: {published_ts} published, {len(chosen) - published_ts} synthesised from trajectory.h5")
    print(f"  destination      : {root}/<outer>/<inner>/")
    for ep, dest in layout[:3]:
        print(f"    {ep.split(PREFIX)[1]}  ->  {dest.relative_to(root.parent)}")
    if args.dry_run:
        print("\n[dry_run] nothing downloaded")
        return 0

    root.mkdir(parents=True, exist_ok=True)

    def run_pool(jobs: list[tuple[str, Path, int]], prog: Progress, label: str) -> list[str]:
        errs: list[str] = []
        print(f"{label}: {len(jobs)} files with {args.workers} workers…", flush=True)
        with cf.ThreadPoolExecutor(args.workers) as ex:
            futs = [ex.submit(fetch, o, d, s, prog) for o, d, s in jobs]
            for fut in cf.as_completed(futs):
                _, err = fut.result()
                if err:
                    errs.append(err)
                    if len(errs) <= 10:
                        print(f"  [download error] {err}", flush=True)
        return errs

    # Phase 1 -- metadata + trajectory.h5, so we know which cameras each episode used.
    small = [j for ep, dest in layout for j in small_jobs(dest, index[ep])]
    small.sort(key=lambda j: -j[2])
    prog1 = Progress(sum(j[2] for j in small), len(small))
    errors = run_pool(small, prog1, "phase 1 (metadata + trajectory)")

    # Phase 2 -- exactly the three mp4s metadata names, largest first so a 400 MB
    # video never becomes an end-of-run straggler.
    vids: list[tuple[str, Path, int]] = []
    missing_cams: list[str] = []
    pruned = 0
    serials_by_dest: dict[Path, list[str]] = {}
    for ep, dest in layout:
        try:
            serials = episode_serials(dest)
        except Exception as exc:  # noqa: BLE001 - keep going, report at the end
            missing_cams.append(f"{dest}: {type(exc).__name__}: {exc}")
            continue
        serials_by_dest[dest] = serials
        jobs, miss = video_jobs(dest, index[ep], serials)
        vids.extend(jobs)
        if miss:
            missing_cams.append(f"{ep}: bucket has no mp4 for serials {miss}")
        pruned += prune_extra_videos(dest, serials)
    vids.sort(key=lambda j: -j[2])
    if pruned:
        print(f"pruned {pruned} file(s) for cameras not referenced by metadata", flush=True)
    prog2 = Progress(sum(j[2] for j in vids), len(vids))
    errors += run_pool(vids, prog2, "phase 2 (videos)")

    got = prog1.done_bytes + prog2.done_bytes
    skipped = prog1.skipped_bytes + prog2.skipped_bytes
    print(f"\ntransferred {human(got)} (skipped {human(skipped)} already present); "
          f"download errors: {len(errors)}", flush=True)
    if missing_cams:
        print(f"episodes with cameras missing from the bucket: {len(missing_cams)}", flush=True)
        for m in missing_cams[:5]:
            print(f"  {m}", flush=True)

    print("synthesising timestamp sidecars…", flush=True)
    synth = 0
    bad: list[str] = []
    for _, dest in layout:
        try:
            synth += synth_timestamps(dest)
        except Exception as exc:  # noqa: BLE001 - report per episode, keep going
            bad.append(f"{dest}: {type(exc).__name__}: {exc}")
            if len(bad) <= 10:
                print(f"  [sidecar error] {bad[-1]}", flush=True)
    print(f"wrote {synth} sidecar files; episodes with sidecar errors: {len(bad)}", flush=True)
    unusable = [str(f.relative_to(root)) for f in root.rglob("*_timestamps.json")
                if not sidecar_usable(f)]
    if unusable:
        print(f"WARNING: {len(unusable)} sidecar(s) are still unusable and their episodes "
              f"WILL fail droid2cei:", file=sys.stderr)
        for u in unusable[:10]:
            print(f"    {u}", file=sys.stderr)

    manifest = root / "_subset_manifest.json"
    manifest.write_text(json.dumps({
        "prefix": PREFIX, "num_episodes": len(layout), "split": args.split,
        "seed": args.seed, "bytes_expected": total,
        "download_errors": errors, "sidecar_errors": bad,
        "unusable_sidecars": unusable,
        "incomplete_episodes": missing_cams,
        "episodes": [{"bucket": ep, "outer": d.parent.name, "inner": d.name,
                      "serials": serials_by_dest.get(d, [])}
                     for ep, d in layout],
    }, indent=2))
    print(f"manifest: {manifest}", flush=True)
    return 1 if (errors or bad) else 0


if __name__ == "__main__":
    sys.exit(main())
