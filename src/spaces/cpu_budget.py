"""Container-aware CPU thread budgeting, shared by every stage that shells out to a
tool (ffmpeg, torch, OpenMP, libswscale, ...) which otherwise assumes it owns the
whole machine.

Why this exists as one module instead of living in each stage. ``os.cpu_count()``
reports the HOST's CPU count, which inside a container is wildly wrong: on a 20-CPU
pod it returned 176, so a naive ``cpu_count // concurrency`` budget handed every one
of 8 concurrent jobs 22 threads -- ~176 threads fighting over 20 usable cores, which
is the oversubscription the budget was supposed to prevent. Two stages independently
hit variants of this:

* rendering (``spaces.rendering.render_cei_episode``): 8 renders/GPU on a 20-CPU node
  tripled per-job latency (129s -> 393s median) because ffmpeg and OpenCV each
  defaulted to "use every core".
* inpainting (``spaces.inpainting.propainter_pipeline``): 8 concurrent ProPainter
  processes all died within ~18s of each other with
  ``av.error.BlockingIOError: [Errno 11] Resource temporarily unavailable`` /
  ``[swscaler] Failed initializing scaling graph`` -- libswscale's internal thread
  pool failing ``pthread_create`` because the pod's AGGREGATE thread count (8 jobs x
  every library inside each spinning up "every core" worth of threads) blew past the
  container's ``pids.max`` cgroup limit at the moment they all started.

Both need the same answer: how many threads can THIS process actually use, given how
many peers it has. ``usable_cores()`` answers the first half; ``thread_budget()``
divides by the second.
"""
from __future__ import annotations

import contextlib
import math
import os
from pathlib import Path


def usable_cores() -> int:
    """Cores this PROCESS may actually use, not the machine's core count.

    Consults, in order: the cgroup v2 quota, the cgroup v1 quota, the scheduler
    affinity mask, and only then ``os.cpu_count()`` -- the first of these that
    resolves to something sane wins, since a container commonly restricts CPU via
    cgroups while ``cpu_count()`` still reports the host's full core count.
    """
    candidates = []
    try:                                     # cgroup v2: "<quota> <period>" or "max ..."
        txt = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if txt and txt[0] != "max":
            candidates.append(math.ceil(int(txt[0]) / int(txt[1])))
    except Exception:
        pass
    try:                                     # cgroup v1
        q = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
        pr = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
        if q > 0 and pr > 0:
            candidates.append(math.ceil(q / pr))
    except Exception:
        pass
    with contextlib.suppress(Exception):
        candidates.append(len(os.sched_getaffinity(0)))
    candidates.append(os.cpu_count() or 8)
    return max(1, min(c for c in candidates if c and c > 0))


def thread_budget(concurrency_env: str, override_env: "str | None" = None,
                  max_threads: int = 16) -> int:
    """Threads this job may use: ``usable_cores() // concurrency``, at least 1.

    ``concurrency_env`` names the env var the orchestrator exports with how many of
    this stage it is running per node (e.g. ``SPACES_RENDER_CONCURRENCY``), so the
    budget tracks the actual oversubscription the orchestrator configured rather than
    a guess. ``override_env``, if given and set to a positive integer, wins outright
    (e.g. ``SPACES_RENDER_THREADS`` for a manual override).
    """
    if override_env:
        v = os.environ.get(override_env)
        if v and v.isdigit() and int(v) > 0:
            return min(int(v), max_threads)
    conc = os.environ.get(concurrency_env)
    n = int(conc) if (conc or "").isdigit() and int(conc) > 0 else 1
    return max(1, min(usable_cores() // max(1, n), max_threads))
