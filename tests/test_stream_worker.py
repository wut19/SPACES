#!/usr/bin/env python3
"""Protocol test for the persistent worker (spaces.pipeline.stream.PersistentWorker).

Drives ``PersistentWorker`` against a tiny *stub* serve script (so no torch /
SAM3 / ProPainter is needed) to verify the orchestrator<->worker handshake used
by ``--persistent_workers`` for the fused SAM3+ProPainter worker:

  * a job (arbitrary payload) written as one JSON line on stdin,
  * the worker writing a ``<done>`` result file,
  * ``submit`` returning that rc, passing the payload through, cleaning up,
  * a dead worker making ``submit`` return non-zero rather than hang,
  * ``shutdown`` stopping the worker cleanly.

Runs on plain CPython (stream.py imports only stdlib + spaces.config/spaces.layout).
Run:  python tests/test_stream_worker.py
"""

from __future__ import annotations

import asyncio
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from spaces.pipeline.stream import PersistentWorker   # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if not cond:
        raise AssertionError(msg)
    _passed += 1
    print(f"  ok: {msg}")


# echoes the payload's "mark" path (to prove payload passthrough), then rc=0.
_STUB_OK = r'''
import sys, json, pathlib
while True:
    line = sys.stdin.readline()
    if not line:
        break
    line = line.strip()
    if not line:
        continue
    job = json.loads(line)
    if job.get("cmd") == "shutdown":
        break
    if job.get("mark"):
        pathlib.Path(job["mark"]).write_text(job["tag"])
    pathlib.Path(job["done"]).write_text(json.dumps({"rc": 0}))
'''

# reads one line then exits WITHOUT writing the done-file (simulates a crash).
_STUB_DIES = r'''
import sys
sys.stdin.readline()
raise SystemExit(3)
'''


def _write(tmp: Path, name: str, body: str) -> Path:
    p = tmp / name
    p.write_text(body)
    return p


async def _happy_path(tmp: Path):
    stub = _write(tmp, "stub_ok.py", _STUB_OK)
    w = PersistentWorker("fused", [sys.executable, "-u", str(stub)], log_root=tmp)
    await w.start()
    rc1 = await w.submit("epA[ext1]", {"mark": str(tmp / "A.txt"), "inpaint": True})
    rc2 = await w.submit("epB[ext2]", {"mark": str(tmp / "B.txt"), "inpaint": False})
    await w.stop()
    check(rc1 == 0 and rc2 == 0, "two sequential jobs both return rc=0")
    check((tmp / "A.txt").read_text() == "epA[ext1]", "payload/tag delivered for job A")
    check((tmp / "B.txt").read_text() == "epB[ext2]", "payload/tag delivered for job B")
    check(not any(tmp.glob(".fused_done_*")), "done-files are cleaned up after each job")


async def _dead_worker(tmp: Path):
    stub = _write(tmp, "stub_dies.py", _STUB_DIES)
    w = PersistentWorker("fused", [sys.executable, "-u", str(stub)], log_root=tmp)
    await w.start()
    rc = await asyncio.wait_for(w.submit("epC[ext1]", {"inpaint": True}), timeout=15)
    check(rc != 0, "submit to a crashed worker returns non-zero (does not hang)")
    for _ in range(40):
        if not w.alive:
            break
        await asyncio.sleep(0.1)
    check(not w.alive, "a crashed worker reports alive == False")
    await w.stop()


async def _fallback_when_dead(tmp: Path):
    """A dead OPTIONAL worker must degrade to subprocesses, not abort the run.

    ``--persistent_workers`` only keeps the models resident; the plain
    ``sam3 -> propainter`` path produces the same artefacts. So every use site
    asks ``_worker_usable()`` first, which reports the death **once** and returns
    False from then on.
    """
    from spaces.pipeline.stream import WorkerPool, _worker_usable

    stub = _write(tmp, "stub_dies2.py", _STUB_DIES)
    pool = WorkerPool([PersistentWorker("fused", [sys.executable, "-u", str(stub)],
                                        log_root=tmp)])
    await pool.start()
    await pool.submit("epD[ext1]", {"inpaint": True})     # kills the stub
    for _ in range(40):
        if not pool.alive:
            break
        await asyncio.sleep(0.1)
    check(not pool.alive, "pool reports not-alive once its only worker died")

    class _Cfg:
        pass

    cfg = _Cfg()
    check(_worker_usable(pool, cfg, "test") is False,
          "_worker_usable() is False for a dead worker (caller falls back)")
    check(getattr(cfg, "_worker_dead_reported", False) is True,
          "the death is recorded so it is reported only once")
    check(_worker_usable(None, cfg, "test") is False,
          "_worker_usable(None) is False (persistent_workers off)")
    note = pool.death_note()
    check(isinstance(note, str), "death_note() returns the worker log tail")
    await pool.stop()


def main() -> int:
    with tempfile.TemporaryDirectory() as d:
        tmp = Path(d)
        print("[test] PersistentWorker happy path")
        asyncio.run(_happy_path(tmp))
        print("[test] PersistentWorker dead-worker handling")
        asyncio.run(_dead_worker(tmp))
        print("[test] dead worker falls back to subprocesses (run continues)")
        asyncio.run(_fallback_when_dead(tmp))
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
