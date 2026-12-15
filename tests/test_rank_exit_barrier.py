#!/usr/bin/env python3
"""The rank-exit barrier: a finished rank must not exit while peers are still working.

REGRESSION UNDER TEST
=====================
Measured on an 8-node run: two ranks finished their shards
and exited 0, the job was immediately marked ``succeed``, and the remaining **six pods
were Terminated mid-render**. 951 of 20,140 composites were lost and the run reported
success. Rank 0's logs showed 645 of 653 renders succeeded with the last 8 cut off
mid-sentence at "offloading render to resident worker" -- in-flight jobs, not failures.

Because ``--order stage`` walks targets in list order, the loss lands on the LAST entries
of ``targets``, which made it look like those embodiments were broken rather than like the
run being truncated.

So: no rank may exit until every rank has published a done-marker.

CPU-only, no torch, no GPU. Runs in about a second.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spaces.pipeline.scheduling import NodeContext, rank_exit_barrier  # noqa: E402

FAILS: list[str] = []


def check(cond: bool, label: str) -> None:
    print(f"  {'ok  ' if cond else 'FAIL'}  {label}")
    if not cond:
        FAILS.append(label)


def test_single_node_never_waits() -> None:
    """world==1 has no peers, so the barrier must be a no-op -- not a 24h stall."""
    print("\n[single node]")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "barrier"
        t0 = time.monotonic()
        ok = rank_exit_barrier(d, NodeContext(rank=0, world=1), timeout=5.0,
                               poll=0.01, log=lambda m: None)
        el = time.monotonic() - t0
        check(ok, "returns True immediately")
        check(el < 1.0, f"did not block (took {el:.2f}s)")
        check((d / "rank0.done").is_file(), "still published its marker")


def test_waits_for_peers_then_releases() -> None:
    """The core property: rank 0 blocks until the last peer marks itself done."""
    print("\n[waits for peers]")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "barrier"
        world = 4
        released: list[float] = []

        def peer(rank: int, delay: float) -> None:
            time.sleep(delay)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"rank{rank}.done").write_text("done\n")

        # Peers finish at staggered times, the last one late -- the real situation.
        threads = [threading.Thread(target=peer, args=(r, 0.15 * r), daemon=True)
                   for r in (1, 2, 3)]
        for t in threads:
            t.start()
        t0 = time.monotonic()
        ok = rank_exit_barrier(d, NodeContext(rank=0, world=world), timeout=20.0,
                               poll=0.02, log=lambda m: None)
        released.append(time.monotonic() - t0)
        for t in threads:
            t.join()
        check(ok, "returned True once all four were done")
        # The last peer marks at ~0.45s; releasing earlier would mean it exited while a
        # peer was still working, which is the bug.
        check(released[0] >= 0.40,
              f"waited for the LAST peer (released after {released[0]:.2f}s, "
              f"last peer at ~0.45s)")
        check(len(list(d.glob("rank*.done"))) == world, "all four markers present")


def test_timeout_does_not_hang_forever() -> None:
    """A hung peer must not block the run forever -- expiry returns False, not a stall."""
    print("\n[timeout]")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "barrier"
        t0 = time.monotonic()
        ok = rank_exit_barrier(d, NodeContext(rank=0, world=3), timeout=0.25,
                               poll=0.02, log=lambda m: None)
        el = time.monotonic() - t0
        check(not ok, "returned False on expiry")
        check(el < 5.0, f"expired promptly ({el:.2f}s)")


def test_unwritable_barrier_does_not_fail_a_finished_run() -> None:
    """If the marker cannot be written the work is still done: report and exit, never raise."""
    print("\n[unwritable]")
    with tempfile.TemporaryDirectory() as td:
        blocker = Path(td) / "blocker"
        blocker.write_text("I am a file, not a directory\n")
        msgs: list[str] = []
        ok = rank_exit_barrier(blocker / "barrier", NodeContext(rank=1, world=4),
                               timeout=1.0, poll=0.01, log=msgs.append)
        check(ok is False, "returned False rather than raising")
        check(any("unavailable" in m for m in msgs),
              f"said why ({msgs[:1]})")


def test_stale_markers_are_why_the_dir_is_run_scoped() -> None:
    """A previous run's markers satisfy the barrier instantly — hence the run-id key.

    This documents the failure mode rather than defending against it inside the barrier:
    the defence is that ``_rank_barrier_dir`` keys the directory by ``SPACES_RUN_ID``, which
    the launcher already requires to be fresh per submission for rank election.
    """
    print("\n[stale markers]")
    with tempfile.TemporaryDirectory() as td:
        d = Path(td) / "barrier"
        d.mkdir(parents=True)
        for r in range(4):                      # leftovers from an earlier run
            (d / f"rank{r}.done").write_text("stale\n")
        t0 = time.monotonic()
        ok = rank_exit_barrier(d, NodeContext(rank=0, world=4), timeout=5.0,
                               poll=0.01, log=lambda m: None)
        check(ok and (time.monotonic() - t0) < 1.0,
              "stale markers release immediately — so the dir MUST be run-scoped")

    # And that it is: the helper must put the run id in the path.
    import os
    from spaces.pipeline import stream as st
    os.environ["SPACES_RUN_ID"] = "unit_test_run_id"
    try:
        cfg = type("C", (), {"intermediate_root": "/tmp/inter"})()
        got = st._rank_barrier_dir(cfg)
        check("unit_test_run_id" in str(got), f"barrier dir is run-scoped: {got}")
    finally:
        del os.environ["SPACES_RUN_ID"]


def main() -> int:
    print("rank-exit barrier — a finished rank must outlive its peers' work")
    test_single_node_never_waits()
    test_waits_for_peers_then_releases()
    test_timeout_does_not_hang_forever()
    test_unwritable_barrier_does_not_fail_a_finished_run()
    test_stale_markers_are_why_the_dir_is_run_scoped()
    print()
    if FAILS:
        print(f"FAILED ({len(FAILS)}): " + "; ".join(FAILS))
        return 1
    print("ALL PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
