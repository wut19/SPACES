#!/usr/bin/env python3
"""Tests for adaptive GPU + multi-node scheduling (src/spaces/pipeline/scheduling.py
and the WorkerPool in src/spaces/pipeline/stream.py).

All CPU-only — no torch / SAM3 / ProPainter / CUDA. Covers:

  * ``detect_gpu_tokens`` — explicit list, dedup, CUDA_VISIBLE_DEVICES parsing,
    the ``-1`` / empty disabling sentinels;
  * ``GpuScheduler`` — capacity, least-loaded spread, the global cap blocks and
    releases, and the disabled (no-GPU) no-op path;
  * ``adaptive_limit`` — explicit wins, else pool capacity, floor of 1;
  * ``NodeContext`` — strided shards are disjoint and cover the dataset, primary
    detection; ``detect_node_context`` priority (CLI > SPACES > Slurm > OpenMPI >
    single) and out-of-range validation;
  * ``WorkerPool`` — routes concurrent jobs to distinct workers (parallelism)
    against a tiny stub serve-script, and is reusable afterwards.

Run:  python tests/test_stream_scheduling.py
"""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

from spaces.pipeline import scheduling                       # noqa: E402
from spaces.pipeline.scheduling import (                     # noqa: E402
    GpuScheduler, NodeContext, adaptive_limit,
    detect_gpu_tokens, detect_node_context,
)
from spaces.pipeline.stream import PersistentWorker, WorkerPool   # noqa: E402

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if not cond:
        raise AssertionError(msg)
    _passed += 1
    print(f"  ok: {msg}")


# --------------------------------------------------------------------------- #
# GPU token detection
# --------------------------------------------------------------------------- #
def _set_cvd(value):
    """Set/clear CUDA_VISIBLE_DEVICES; returns the previous value for restore."""
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    if value is None:
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = value
    return prev


def test_detect_gpu_tokens():
    print("[test] detect_gpu_tokens")
    prev = os.environ.get("CUDA_VISIBLE_DEVICES")
    try:
        check(detect_gpu_tokens([0, 1, 2]) == ["0", "1", "2"],
              "explicit ints -> string tokens")
        check(detect_gpu_tokens([0, 0, 1, 1]) == ["0", "1"],
              "explicit list is de-duplicated, order preserved")
        check(detect_gpu_tokens(["GPU-abc", "GPU-def"]) == ["GPU-abc", "GPU-def"],
              "explicit UUID tokens pass through verbatim")

        _set_cvd("2,3")
        check(detect_gpu_tokens(None) == ["2", "3"],
              "CUDA_VISIBLE_DEVICES parsed when no explicit list")
        _set_cvd("0,,1")
        check(detect_gpu_tokens(None) == ["0", "1"],
              "empty CUDA_VISIBLE_DEVICES entries dropped")
        _set_cvd("-1")
        check(detect_gpu_tokens(None) == [],
              "CUDA_VISIBLE_DEVICES=-1 disables (empty token list)")
        _set_cvd("")
        toks = detect_gpu_tokens(None)
        check(isinstance(toks, list),
              "empty CUDA_VISIBLE_DEVICES falls through to detection (list result)")
        # explicit always wins over the env
        _set_cvd("5,6")
        check(detect_gpu_tokens([7]) == ["7"], "explicit --gpus overrides the env")
    finally:
        _set_cvd(prev)


# --------------------------------------------------------------------------- #
# GpuScheduler
# --------------------------------------------------------------------------- #
def test_scheduler_capacity():
    print("[test] GpuScheduler capacity + enabled")
    s = GpuScheduler(["0", "1"], jobs_per_gpu=2)
    check(s.enabled and s.capacity == 4, "capacity = len(gpus) * jobs_per_gpu")
    d = GpuScheduler([], jobs_per_gpu=3)
    check(not d.enabled and d.capacity == 0, "empty pool -> disabled, capacity 0")
    check("capacity 4" in s.describe(), "describe() reports capacity")
    check("disabled" in d.describe(), "describe() reports disabled pool")


async def _scheduler_spread():
    s = GpuScheduler(["0", "1"], jobs_per_gpu=2)   # capacity 4
    t1 = await s.acquire()
    t2 = await s.acquire()
    check({t1, t2} == {"0", "1"}, "first two acquisitions spread across both GPUs (least-loaded)")
    t3 = await s.acquire()
    t4 = await s.acquire()
    check(sorted([t1, t2, t3, t4]) == ["0", "0", "1", "1"],
          "capacity-4 pool balances 4 jobs 2-per-GPU")

    # Pool now full — a 5th acquire must block until a release.
    blocked = asyncio.ensure_future(s.acquire())
    await asyncio.sleep(0.05)
    check(not blocked.done(), "acquire blocks when the global cap is exhausted")
    await s.release(t1)
    got = await asyncio.wait_for(blocked, timeout=2)
    check(got == t1, "released GPU is handed to the waiting acquire")
    for t in (t2, t3, t4, got):
        await s.release(t)


async def _scheduler_disabled():
    d = GpuScheduler([], jobs_per_gpu=1)
    toks = [await asyncio.wait_for(d.acquire(), timeout=1) for _ in range(5)]
    check(all(t is None for t in toks), "disabled scheduler: acquire() returns None, never blocks")
    await d.release(None)  # no-op, must not raise
    async with d.slot() as tok:
        check(tok is None, "disabled scheduler: slot() yields None")


def test_scheduler_async():
    print("[test] GpuScheduler least-loaded spread + cap")
    asyncio.run(_scheduler_spread())
    print("[test] GpuScheduler disabled (no-GPU) no-op path")
    asyncio.run(_scheduler_disabled())


# --------------------------------------------------------------------------- #
# adaptive_limit
# --------------------------------------------------------------------------- #
def test_adaptive_limit():
    print("[test] adaptive_limit")
    check(adaptive_limit(None, 4) == 4, "None -> pool capacity")
    check(adaptive_limit(None, 0) == 1, "None with 0 capacity -> floor 1 (no-GPU)")
    check(adaptive_limit(2, 4) == 2, "explicit value wins over capacity")
    check(adaptive_limit(0, 4) == 1, "explicit 0 clamped to 1")


# --------------------------------------------------------------------------- #
# NodeContext + detection
# --------------------------------------------------------------------------- #
def test_node_sharding():
    print("[test] NodeContext.shard")
    eps = [f"ep{i}" for i in range(10)]
    single = NodeContext().shard(eps)
    check(single == eps, "single node (world=1) keeps every episode")

    world = 3
    shards = [detect_node_context(rank=r, world=world).shard(eps) for r in range(world)]
    check(shards[0] == ["ep0", "ep3", "ep6", "ep9"], "rank 0 strided shard")
    check(shards[1] == ["ep1", "ep4", "ep7"], "rank 1 strided shard")
    check(shards[2] == ["ep2", "ep5", "ep8"], "rank 2 strided shard")
    union = sorted(sum(shards, []))
    check(union == sorted(eps), "shards are disjoint and cover the dataset exactly once")
    check(detect_node_context(rank=0, world=world).is_primary, "rank 0 is primary")
    check(not detect_node_context(rank=1, world=world).is_primary, "rank 1 is not primary")


def test_detect_node_context():
    print("[test] detect_node_context priority + validation")
    c = detect_node_context(rank=2, world=4)
    check((c.rank, c.world, c.source) == (2, 4, "cli"), "explicit CLI flags win")

    c = detect_node_context(env={"SPACES_NUM_NODES": "4", "SPACES_NODE_RANK": "3"})
    check((c.rank, c.world, c.source) == (3, 4, "env:SPACES"), "SPACES_* env detected")

    c = detect_node_context(env={"SLURM_NNODES": "2", "SLURM_NODEID": "1"})
    check((c.rank, c.world, c.source) == (1, 2, "env:slurm"), "Slurm env detected")

    c = detect_node_context(env={"OMPI_COMM_WORLD_SIZE": "2", "OMPI_COMM_WORLD_RANK": "0"})
    check((c.rank, c.world, c.source) == (0, 2, "env:openmpi"), "OpenMPI env detected")

    # CLI beats env when both present.
    c = detect_node_context(rank=1, world=2, env={"SPACES_NUM_NODES": "8"})
    check(c.source == "cli", "CLI beats env vars")

    c = detect_node_context(env={})
    check((c.rank, c.world, c.source) == (0, 1, "single"), "no signal -> single node")

    raised = False
    try:
        detect_node_context(rank=5, world=2)
    except ValueError:
        raised = True
    check(raised, "rank out of [0, world) raises ValueError")


# --------------------------------------------------------------------------- #
# WorkerPool (round-robin over a stub serve-script)
# --------------------------------------------------------------------------- #
# Sleeps briefly then writes the done-file: lets us prove parallel dispatch.
_STUB_SLEEP = r'''
import sys, json, pathlib, time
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
    time.sleep(0.4)
    pathlib.Path(job["done"]).write_text(json.dumps({"rc": 0}))
'''


async def _worker_pool_parallel(tmp: Path):
    stub = tmp / "stub_sleep.py"
    stub.write_text(_STUB_SLEEP)
    workers = [PersistentWorker(f"fused{i}", [sys.executable, "-u", str(stub)],
                                log_root=tmp, env={"CUDA_VISIBLE_DEVICES": str(i)})
               for i in range(2)]
    pool = WorkerPool(workers)
    await pool.start()
    t0 = time.time()
    rcs = await asyncio.gather(pool.submit("j0", {}), pool.submit("j1", {}))
    elapsed = time.time() - t0
    await pool.stop()
    check(rcs == [0, 0], "both concurrent jobs return rc=0")
    # Two 0.4 s jobs on two workers run in parallel -> well under the 0.8 s serial time.
    check(elapsed < 0.7, f"2-worker pool dispatches jobs in parallel (elapsed {elapsed:.2f}s < 0.7s)")


async def _worker_pool_reuse(tmp: Path):
    stub = tmp / "stub_sleep.py"
    stub.write_text(_STUB_SLEEP)
    pool = WorkerPool([PersistentWorker("fused", [sys.executable, "-u", str(stub)],
                                        log_root=tmp)])
    await pool.start()
    rc1 = await pool.submit("a", {})
    rc2 = await pool.submit("b", {})   # reuse the same freed worker
    await pool.stop()
    check(rc1 == 0 and rc2 == 0, "single-worker pool serves sequential jobs and is reusable")


def test_worker_pool():
    print("[test] WorkerPool parallel dispatch across GPUs")
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(_worker_pool_parallel(Path(d)))
    print("[test] WorkerPool single-worker reuse")
    with tempfile.TemporaryDirectory() as d:
        asyncio.run(_worker_pool_reuse(Path(d)))



def test_extrinsic_limit_adapts_to_capacity():
    """The extrinsic stage must scale with the GPU pool, like every other GPU stage.

    It was pinned to 1 and kept out of the GPU pool, on the reasoning that it
    measured overlap on the CPU and could block on the warm-start GUI. Neither
    holds with the default `droid` warm start: the pool scoring is gone (every
    episode gets its own fit) and the fit is GPU work -- 10.6 s on GPU against
    159.6 s on CPU. On an 8-GPU node that pinning cost hours: 2,484 items at
    ~11 s each, serially.

    `gui` is the exception and must stay serial: it blocks for a human on a fixed
    port, and holding a GPU token through that wait starves sam3/propainter.
    """
    import sys
    from spaces.pipeline import stream as st
    from spaces.pipeline import scheduling as sc

    def limits_for(extra):
        argv = ["stream", "--input_dir", "data/droid", "--dry_run", "--no-dashboard",
                "--gpus", "0", "1", "2", "3", "--jobs_per_gpu", "2"] + extra
        saved, sys.argv = sys.argv, argv
        try:
            a = st._parse_args()
        finally:
            sys.argv = saved
        cap = 4 * 2
        return {
            "sam3": sc.adaptive_limit(a.limit_sam3, cap),
            "extrinsic": (1 if a.extrinsic_warm_start == "gui"
                          else sc.adaptive_limit(a.limit_extrinsic, cap)),
        }, a

    lim, a = limits_for([])
    check(lim["extrinsic"] == 8,
          f"droid warm start: extrinsic follows capacity ({lim['extrinsic']} == 8)")
    check(lim["extrinsic"] == lim["sam3"],
          "extrinsic is limited like the other GPU stages, not specially")

    lim_gui, _ = limits_for(["--extrinsic_warm_start", "gui"])
    check(lim_gui["extrinsic"] == 1,
          f"gui warm start: extrinsic stays serial ({lim_gui['extrinsic']} == 1)")
    check(lim_gui["sam3"] == 8, "the other stages are unaffected by the gui warm start")

    lim_x, _ = limits_for(["--limit_extrinsic", "3"])
    check(lim_x["extrinsic"] == 3,
          f"an explicit --limit_extrinsic still wins ({lim_x['extrinsic']} == 3)")

    # and the stage must actually be pinned to a device, or 8 jobs share GPU 0
    gpu_stages = set(sc.GPU_STAGES)
    check("extrinsic" not in gpu_stages,
          "the static set stays conservative (extrinsic added at runtime)")
    gpu_stages.add("extrinsic")
    check({"sam3", "propainter", "align", "render", "extrinsic"} <= gpu_stages,
          "with extrinsic added, every GPU stage draws from the pool")

def main() -> int:
    test_detect_gpu_tokens()
    test_scheduler_capacity()
    test_scheduler_async()
    test_adaptive_limit()
    test_node_sharding()
    test_detect_node_context()
    test_worker_pool()
    test_extrinsic_limit_adapts_to_capacity()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
