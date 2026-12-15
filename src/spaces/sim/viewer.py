"""Browser viewer: the source demonstrations next to what SPACES made of them, per episode.

    python -m spaces.sim.viewer --root data          # then open http://127.0.0.1:8010/

For each episode: the Franka source videos (with the SAM 3 and ground-truth masks as
overlays), the generated target-robot composites, the robot-only render, the ProPainter
background, the replay in the evaluation scene when one was recorded, the source and
retargeted joint trajectories, and the filter / QA / replay verdicts.

``--root`` is the directory holding the ``<name>_cei`` / ``_cei_intermediate`` /
``_cei_final`` trees, or ``s3://bucket/prefix``, read through s3cmd with every file cached
under ``--cache``. The viewer only reads. A dataset whose episodes were linked from another
one names its origin in ``_sim_linked_from.json``; the viewer reads the demonstrations,
masks and backgrounds from there, which also covers an S3 store that does not follow
symlinks.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

from spaces import layout

DEFAULT_ROOT = str(Path(__file__).resolve().parents[3] / "data")
CAMERAS = ("ext1", "ext2")
KEY_RE = re.compile(r"^[A-Za-z0-9_.\-/]+$")
TYPES = {".mp4": "video/mp4", ".png": "image/png", ".json": "application/json",
         ".jsonl": "application/json", ".txt": "text/plain; charset=utf-8"}
FILTER_FIELDS = ("reasons", "iou", "grasp_cover", "grasp_cover_cut", "grasp_shift_excess_px",
                 "grasp_shift_cut_px", "pad_tip_mm", "ext_gripper_cover", "ext_arm_iou", "joint_sat")


def safe_key(key: str) -> str | None:
    """A relative key under the data root, or None (no absolute paths, no '..')."""
    key = key.strip("/")
    if not key or not KEY_RE.match(key) or ".." in PurePosixPath(key).parts:
        return None
    return key


class Store:
    """Read-only access to the data root: a directory, or s3://bucket/prefix via s3cmd."""

    def __init__(self, root: str, cache: Path, s3cmd: str):
        self.s3 = root.startswith("s3://")
        self.root = root.rstrip("/")
        self.cache = Path(cache).expanduser()
        self.s3cmd = s3cmd
        self._locks: dict[str, threading.Lock] = {}
        self._guard = threading.Lock()
        self.pool = ThreadPoolExecutor(max_workers=8)

    def ls(self, key: str) -> list[tuple[str, bool]]:
        """(name, is_dir) of the entries under key."""
        key = key.strip("/")
        if not self.s3:
            p = Path(self.root) / key
            return sorted((c.name, c.is_dir()) for c in p.iterdir()) if p.is_dir() else []
        url = f"{self.root}/{key}/" if key else f"{self.root}/"
        r = subprocess.run([self.s3cmd, "ls", url], capture_output=True, text=True, timeout=300)
        out = []
        for line in r.stdout.splitlines():
            parts = line.split()
            if parts and parts[-1].startswith("s3://"):
                out.append((parts[-1].rstrip("/").rsplit("/", 1)[-1], parts[0] == "DIR"))
        return sorted(out)

    def entries(self, key: str) -> dict[str, str]:
        """{name: 'dir' | 'file' | 'link'} under key. Through the S3 gateway a symlink is
        a small object holding its target path (and cannot be downloaded)."""
        key = key.strip("/")
        if not self.s3:
            p = Path(self.root) / key
            if not p.is_dir():
                return {}
            return {c.name: "link" if c.is_symlink() else ("dir" if c.is_dir() else "file")
                    for c in p.iterdir()}
        r = subprocess.run([self.s3cmd, "ls", f"{self.root}/{key}/"], capture_output=True,
                           text=True, timeout=300)
        out = {}
        for line in r.stdout.splitlines():
            parts = line.split()
            if not parts or not parts[-1].startswith("s3://"):
                continue
            name = parts[-1].rstrip("/").rsplit("/", 1)[-1]
            if parts[0] == "DIR":
                out[name] = "dir"
            else:
                size = int(parts[2]) if len(parts) >= 4 and parts[2].isdigit() else 0
                out[name] = "link" if size < 512 and not name.endswith((".json", ".txt")) else "file"
        return out

    def path(self, key: str, fresh: bool = False) -> Path | None:
        """Local path of the file at key (downloaded on first use), or None if absent."""
        if not self.s3:
            p = Path(self.root) / key
            return p if p.is_file() else None
        dst = self.cache / key
        if dst.is_file() and not fresh:
            return dst
        with self._guard:
            lock = self._locks.setdefault(key, threading.Lock())
        with lock:
            if dst.is_file() and not fresh:
                return dst
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(f".{dst.name}.{uuid.uuid4().hex}")
            r = subprocess.run([self.s3cmd, "get", "--no-progress", "--force",
                                f"{self.root}/{key}", str(tmp)],
                               capture_output=True, text=True, timeout=900)
            if r.returncode != 0 or not tmp.is_file():
                tmp.unlink(missing_ok=True)
                return dst if dst.is_file() else None
            os.replace(tmp, dst)
            return dst

    def json(self, key: str, fresh: bool = False):
        p = self.path(key, fresh=fresh)
        if p is None:
            return None
        try:
            return json.loads(p.read_text())
        except ValueError:
            return None

    def jsonl(self, key: str, fresh: bool = False) -> list[dict]:
        p = self.path(key, fresh=fresh)
        if p is None:
            return []
        rows = []
        for line in p.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except ValueError:
                pass
        return rows

    def prefetch(self, keys) -> None:
        for k in keys:
            self.pool.submit(self.path, k)


class Datasets:
    """The CEI datasets under the root: <name>_cei, _cei_intermediate, _cei_final, _eval."""

    def __init__(self, store: Store):
        self.s = store
        self._index: dict = {}
        self._chain: dict = {}
        self._lock = threading.Lock()

    def names(self) -> list[str]:
        return [n[:-len("_cei_final")] for n, d in self.s.ls("") if d and n.endswith("_cei_final")]

    def chain(self, name: str) -> list[str]:
        """[name, the dataset it links, ...]; the last holds the demos, masks, backgrounds."""
        if name not in self._chain:
            out = [name]
            for _ in range(8):
                j = self.s.json(f"{out[-1]}_cei/_sim_linked_from.json", fresh=True)
                src = PurePosixPath(str((j or {}).get("from", ""))).name
                if not src.endswith("_cei") or src[:-4] in out:
                    break
                out.append(src[:-4])
            self._chain[name] = out
        return self._chain[name]

    def targets(self, name: str) -> list[str]:
        return [n for n, d in self.s.ls(f"{name}_cei_final") if d and not n.startswith(("_", "."))]

    def index(self, name: str, target: str, refresh: bool = False) -> dict:
        key = (name, target)
        with self._lock:
            if key in self._index and not refresh:
                return self._index[key]
        eps = [n for n, d in self.s.ls(f"{name}_cei_final/{target}") if d]
        rep = self.s.json(f"{name}_cei_final/_filter_report.json", fresh=True) or {}
        filt: dict = {}
        for it in rep.get("items", []):
            if it.get("target", target) == target:
                filt.setdefault(it["ep"], {})[it["camera"]] = {k: it.get(k) for k in FILTER_FIELDS}
        replay = {r["episode"]: r for r in self.s.jsonl(f"{name}_eval/replay/episodes.jsonl",
                                                          fresh=True)}
        videos = {n for n, d in self.s.ls(f"{name}_eval/replay/videos") if not d}
        qa: dict = {}
        for n, d in self.s.ls(f"{name}_cei_intermediate"):
            if not d and n.startswith("_sim_qa") and n.endswith(".json"):
                for it in (self.s.json(f"{name}_cei_intermediate/{n}", fresh=True) or {}).get("items", []):
                    ep = str(it.get("episode") or it.get("ep") or "").split("/")[0]
                    if ep and it.get("camera"):
                        qa.setdefault(ep, {})[it["camera"]] = it
        rows = []
        for ep in eps:
            r = replay.get(ep, {})
            rows.append({
                "ep": ep, "task": ep.rsplit("_", 1)[0],
                "filter": {c: (filt.get(ep, {}).get(c) or {}).get("reasons") for c in CAMERAS},
                "replay": ({k: r.get(k) for k in ("success", "max_lift_mm", "contact_steps")}
                           if r else None),
                "replay_video": f"replay_{ep}_ext1.mp4" in videos,
            })
        out = {"name": name, "target": target, "chain": self.chain(name), "episodes": rows,
               "filter": filt, "replay": replay, "qa": qa, "videos": sorted(videos),
               "summary": {"episodes": len(rows),
                           "flagged": sum(1 for x in rows if any(x["filter"].values())),
                           "replayed": sum(1 for x in rows if x["replay"]),
                           "replay_success": sum(1 for x in rows if (x["replay"] or {}).get("success"))}}
        with self._lock:
            self._index[key] = out
        return out

    def evals(self, name: str) -> dict:
        """The dataset's policy-eval runs (<name>_eval/policy_<tag>_<camera>), with their
        rollouts grouped by layout: every run evaluates the same (task, seed) layouts."""
        runs, layouts = [], {}
        for run in [n for n, d in self.s.ls(f"{name}_eval") if d and n.startswith("policy_")]:
            base = f"{name}_eval/{run}"
            cam = run.rsplit("_", 1)[-1]
            summ = self.s.json(f"{base}/summary.json", fresh=True) or {}
            vids = {n for n, d in self.s.ls(f"{base}/videos") if not d}
            for r in self.s.jsonl(f"{base}/episodes.jsonl", fresh=True):
                if "task" not in r or "seed" not in r:
                    continue
                v = f"policy_{r['task']}_{r['seed']}_{cam}.mp4"
                lay = layouts.setdefault(f"{r['task']}_{r['seed']}",
                                         {"task": r["task"], "seed": r["seed"], "runs": {}})
                lay["runs"][run] = {k: r.get(k) for k in ("success", "first_success_step", "steps",
                                                           "final_info", "error")}
                lay["runs"][run]["video"] = f"{base}/videos/{v}" if v in vids else None
            runs.append({"run": run, "camera": cam, "videos": len(vids),
                         "summary": {k: summ.get(k) for k in ("episodes", "success", "rate",
                                                               "per_task", "policy")}})
        return {"name": name, "runs": runs,
                "layouts": sorted(layouts.values(), key=lambda x: (x["task"], x["seed"]))}

    def _holder(self, chain: list[str], suffix: str, rel: str, name: str, kind: str) -> str:
        """The first dataset of the chain whose <d><suffix>/<rel>/<name> is a real `kind`
        ('file' or 'dir'), not a link; the chain's last dataset if none is."""
        for d in chain:
            if self.s.entries(f"{d}{suffix}/{rel}").get(name) == kind:
                return d
        return chain[-1]

    def episode(self, name: str, target: str, ep: str) -> dict:
        idx = self.index(name, target)
        chain = self.chain(name)
        rel = f"{ep}/{ep}"
        # A dataset can mix linked episodes and its own (linked, then extended by collect), so
        # the holder of the demos, masks and backgrounds is found per episode.
        src = self._holder(chain, "_cei", rel, "ext1.mp4", "file")
        msk = self._holder(chain, "_cei_intermediate", rel, "masks", "dir")
        inp = self._holder(chain, "_cei_intermediate", rel, "inpainted", "dir")
        gt = self._holder(chain, "_cei", rel, "_gt", "dir")
        origin = src
        inter = f"{name}_cei_intermediate"
        media, masks = {}, {}
        for cam in CAMERAS:
            media[f"source_{cam}"] = f"{src}_cei/{rel}/{cam}.mp4"
            media[f"generated_{cam}"] = f"{name}_cei_final/{target}/{rel}/{cam}.mp4"
            media[f"robot_{cam}"] = (layout.render_dir(inter, rel, target, cam) / "videos"
                                     / f"cei_{cam}_deform_robot.mp4").as_posix()
            media[f"inpainted_{cam}"] = layout.inpaint_mp4(f"{inp}_cei_intermediate", rel, cam).as_posix()
            masks[f"sam3_{cam}"] = layout.mask_dir(f"{msk}_cei_intermediate", rel, cam).as_posix()
            masks[f"gt_{cam}"] = f"{gt}_cei/{rel}/_gt/{cam}/masks"
        media["source_wrist"] = f"{src}_cei/{rel}/wrist1.mp4"
        if f"replay_{ep}_ext1.mp4" in idx["videos"]:
            media["replay_ext1"] = f"{name}_eval/replay/videos/replay_{ep}_ext1.mp4"
        self.s.prefetch(media.values())
        src = self.s.json(f"{name}_cei/{rel}/{ep}.json") or {}
        fin = self.s.json(f"{name}_cei_final/{target}/{rel}/{ep}.json") or {}
        return {
            "ep": ep, "dataset": name, "target": target, "origin": origin,
            "fps": fin.get("fps") or src.get("fps") or 15.0,
            "num_frames": fin.get("num_frames") or src.get("num_frames") or 0,
            "prompt": fin.get("task_instruction") or src.get("task_instruction"),
            "sim": fin.get("sim") or src.get("sim"),
            # a dexterous source (spaces.sim.collect_robot --layout cei) names its joints and
            # records its measured closure; the Franka's are DROID's 7 joints + gripper
            "source_robot": (src.get("sim") or {}).get("robot") or "franka_robotiq",
            "source_joints": src.get("qpos_joints")
                             or [f"joint{i}" for i in range(1, 8)] + ["gripper (0 open, 1 closed)"],
            "source_arm_joints": src.get("arm_joints") or [],
            "source_closure": ([f.get("gripper_position") for f in src.get("frames", [])]
                               if src.get("qpos_joints") else []),
            "source_qpos": [f.get("qpos") for f in src.get("frames", [])],
            "target_joints": fin.get("qpos_joints") or [],
            "target_arm_joints": fin.get("arm_joints") or [],
            "target_qpos": [f.get("qpos") for f in fin.get("frames", [])],
            # native demos / replays record the commanded target per frame
            "target_action": [f.get("action") for f in fin.get("frames", [])],
            "kind": fin.get("kind") or "spaces_composite",
            "filter": idx["filter"].get(ep, {}), "qa": idx["qa"].get(ep, {}),
            "replay": idx["replay"].get(ep), "media": media, "masks": masks,
        }


def make_handler(ds: Datasets, html: Path):
    from http.server import BaseHTTPRequestHandler
    from urllib.parse import parse_qs, unquote, urlparse

    class H(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):            # quiet: media requests are many
            pass

        def _json(self, obj, code=200):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _file(self, p: Path, head: bool, ctype: str | None = None):
            size = p.stat().st_size
            start, end, code = 0, size - 1, 200
            rng = self.headers.get("Range", "")
            if rng.startswith("bytes="):
                a, _, b = rng[6:].split(",")[0].strip().partition("-")
                try:
                    if a:
                        start, end = int(a), (int(b) if b else size - 1)
                    else:
                        start = max(0, size - int(b))
                except ValueError:
                    start, end = 0, size - 1
                end = min(end, size - 1)
                if start > end:
                    self.send_response(416)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                code = 206
            self.send_response(code)
            self.send_header("Content-Type", ctype or TYPES.get(p.suffix, "application/octet-stream"))
            self.send_header("Accept-Ranges", "bytes")
            self.send_header("Content-Length", str(end - start + 1))
            self.send_header("Cache-Control", "max-age=3600")
            if code == 206:
                self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
            self.end_headers()
            if head:
                return
            with open(p, "rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    chunk = f.read(min(1 << 20, left))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    left -= len(chunk)

        def _route(self, head: bool):
            u = urlparse(self.path)
            q = {k: v[0] for k, v in parse_qs(u.query).items()}
            try:
                if u.path in ("/", "/index.html"):
                    return self._file(html, head, "text/html; charset=utf-8")
                if u.path == "/api/datasets":
                    return self._json({"root": ds.s.root, "datasets": ds.names()})
                if u.path == "/api/dataset":
                    return self._json({"name": q["name"], "targets": ds.targets(q["name"]),
                                       "chain": ds.chain(q["name"])})
                if u.path == "/api/episodes":
                    idx = ds.index(q["name"], q["target"], refresh=q.get("refresh") == "1")
                    return self._json({k: idx[k] for k in ("name", "target", "chain", "episodes",
                                                           "summary")})
                if u.path == "/api/episode":
                    return self._json(ds.episode(q["name"], q["target"], q["ep"]))
                if u.path == "/api/evals":
                    return self._json(ds.evals(q["name"]))
                if u.path.startswith("/file/"):
                    key = safe_key(unquote(u.path[len("/file/"):]))
                    if key is None or PurePosixPath(key).suffix not in TYPES:
                        print(f"[viewer] 400 bad key {u.path}", flush=True)
                        return self._json({"error": "bad key"}, 400)
                    p = ds.s.path(key)
                    if p is None:
                        print(f"[viewer] 404 missing {key}", flush=True)
                        return self._json({"error": f"missing {key}"}, 404)
                    return self._file(p, head)
                return self._json({"error": "not found"}, 404)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except KeyError as e:
                self._json({"error": f"missing parameter {e}"}, 400)
            except Exception as e:                                   # noqa: BLE001
                print(f"[viewer] 500 {self.path}: {type(e).__name__}: {e}", flush=True)
                self._json({"error": f"{type(e).__name__}: {e}"}, 500)

        def do_GET(self):
            self._route(head=False)

        def do_HEAD(self):
            self._route(head=True)

    return H


def main() -> int:
    from http.server import ThreadingHTTPServer

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=DEFAULT_ROOT,
                    help="data root: a directory, or s3://bucket/prefix (default: the repository's data/)")
    ap.add_argument("--cache", default="~/.cache/spaces_viewer", help="download cache (S3 root only)")
    ap.add_argument("--s3cmd", default=shutil.which("s3cmd") or str(Path("~/.local/bin/s3cmd").expanduser()))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8010)
    a = ap.parse_args()
    store = Store(a.root, Path(a.cache), a.s3cmd)
    html = Path(__file__).with_name("viewer.html")
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(Datasets(store), html))
    srv.daemon_threads = True
    print(f"[viewer] data {a.root}" + (f" (cache {store.cache})" if store.s3 else ""))
    print(f"[viewer] open http://{a.host}:{a.port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
