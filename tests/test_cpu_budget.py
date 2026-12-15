#!/usr/bin/env python
"""spaces.cpu_budget: container-aware CPU thread budgeting (CPU, no GPU deps).

Regression target: 8 concurrent ProPainter processes on batch4 all died within
~18s of each other with

    av.error.BlockingIOError: [Errno 11] Resource temporarily unavailable
    [swscaler] Failed initializing scaling graph (Resource temporarily unavailable)

-- libswscale's internal thread pool failing pthread_create because the pod's
AGGREGATE thread count (8 jobs x every library inside each defaulting to "use every
core") blew past the container's pids.max cgroup limit at the moment they all
started. inference_propainter.py sets no thread limits of its own, so nothing
bounded that aggregate.

Also covers the specific bug the budget was FIRST written to avoid (in
render_cei_episode, before being extracted here so propainter could share it):
os.cpu_count() reports the HOST's core count, which inside a container can be wildly
larger than what the process may actually use, silently defeating any
divide-by-concurrency budget built on top of it.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from spaces import cpu_budget  # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _clear_env() -> None:
    for k in list(os.environ):
        if k.startswith("SPACES_") and ("CONCURRENCY" in k or "THREADS" in k):
            del os.environ[k]


def test_usable_cores_is_sane() -> None:
    print("[test] usable_cores() returns a small positive number, not a host artifact")
    n = cpu_budget.usable_cores()
    check(1 <= n <= 512, f"usable_cores() = {n} is in a plausible range")


def test_thread_budget_divides_by_concurrency() -> None:
    print("[test] thread_budget divides usable_cores() by the stage's concurrency")
    _clear_env()
    cores = cpu_budget.usable_cores()
    os.environ["SPACES_PROPAINTER_CONCURRENCY"] = "8"
    got = cpu_budget.thread_budget("SPACES_PROPAINTER_CONCURRENCY",
                                   override_env="SPACES_PROPAINTER_THREADS")
    check(got == max(1, min(cores // 8, 16)),
          f"budget at concurrency=8 ({got}) matches usable_cores // 8 (capped at 16)")
    check(got >= 1, "budget is never zero, even when heavily oversubscribed")
    _clear_env()


def test_override_wins() -> None:
    print("[test] the override env, when set, wins outright")
    _clear_env()
    os.environ["SPACES_PROPAINTER_CONCURRENCY"] = "8"
    os.environ["SPACES_PROPAINTER_THREADS"] = "3"
    got = cpu_budget.thread_budget("SPACES_PROPAINTER_CONCURRENCY",
                                   override_env="SPACES_PROPAINTER_THREADS")
    check(got == 3, f"explicit override (3) beats the computed budget ({got})")
    _clear_env()


def test_no_concurrency_env_defaults_to_one() -> None:
    print("[test] missing concurrency env behaves as concurrency=1, not unbounded")
    _clear_env()
    got = cpu_budget.thread_budget("SPACES_PROPAINTER_CONCURRENCY",
                                   override_env="SPACES_PROPAINTER_THREADS")
    check(got == min(cpu_budget.usable_cores(), 16),
          f"no env set -> whole usable budget (capped), not a crash or zero ({got})")


def test_propainter_pipeline_wires_the_budget() -> None:
    """The regression's actual call site: propainter_pipeline sets the same
    thread-limiting env vars render_cei_episode already relies on, sized from
    SPACES_PROPAINTER_CONCURRENCY."""
    print("[test] propainter_pipeline._cpu_thread_budget uses SPACES_PROPAINTER_CONCURRENCY")
    from spaces.inpainting import propainter_pipeline as pp
    _clear_env()
    os.environ["SPACES_PROPAINTER_CONCURRENCY"] = "8"
    got = pp._cpu_thread_budget()
    check(got == cpu_budget.thread_budget("SPACES_PROPAINTER_CONCURRENCY",
                                          override_env="SPACES_PROPAINTER_THREADS"),
          f"propainter_pipeline delegates to the shared budget ({got})")
    _clear_env()


def test_orchestrator_exports_propainter_concurrency() -> None:
    """The dispatch side of the fix: stream.py must actually EXPORT the env the
    subprocess reads, sized from the propainter stage's configured limit."""
    print("[test] stream.py's propainter dispatch exports SPACES_PROPAINTER_CONCURRENCY")
    src = (_REPO_ROOT / "src/spaces/pipeline/stream.py").read_text()
    n = src.count('"SPACES_PROPAINTER_CONCURRENCY": str(cfg.limits.get("propainter"')
    check(n == 2, f"both propainter dispatch sites (stage-major + streaming) "
                  f"export the concurrency ({n} found, want 2)")


def main() -> int:
    test_usable_cores_is_sane()
    test_thread_budget_divides_by_concurrency()
    test_override_wins()
    test_no_concurrency_env_defaults_to_one()
    test_propainter_pipeline_wires_the_budget()
    test_orchestrator_exports_propainter_concurrency()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
