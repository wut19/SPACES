"""
Adaptive **GPU + node scheduling** for the streaming orchestrator
(:mod:`spaces.pipeline.stream`).

The orchestrator itself is a single ``asyncio`` process that fans work out to
per-stage subprocesses. This module lets that fan-out scale *adaptively* across:

* **one GPU** — the historical default. With a single visible GPU every
  GPU-bound stage is pinned to it and the per-stage semaphores serialise the
  work exactly as before.
* **many GPUs on one node** — a :class:`GpuScheduler` hands each GPU-bound
  subprocess a physical device via ``CUDA_VISIBLE_DEVICES``. Capacity is
  ``len(gpus) * jobs_per_gpu``; assignment is *least-loaded* so work spreads
  evenly. The per-stage concurrency limits default to that capacity so a fresh
  run fills every card without any manual ``--limit_*`` tuning.
* **many nodes** — :class:`NodeContext` sequences the episode list into disjoint
  *strided* shards (``episodes[rank::world]``). Every node runs the same
  idempotent orchestrator over its own shard against the shared filesystem, so
  the union of all nodes covers the dataset exactly once. Detection is
  automatic from Slurm / OpenMPI / explicit env vars, and can be overridden on
  the CLI.

Everything here is intentionally free of heavy imports (no ``torch``) so it can
be unit-tested on plain CPython — the GPU/node runtime effects live in
:mod:`spaces.pipeline.stream`, which consumes these primitives.
"""

from __future__ import annotations

import asyncio
import time
import contextlib
import os
import shutil
import subprocess
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

# Stages that occupy the GPU (and therefore participate in GPU scheduling).
# ``droid2cei`` is ffmpeg/CPU-bound and is deliberately excluded — it stays on
# its own CPU-parallel semaphore.
GPU_STAGES: frozenset[str] = frozenset(
    # `extrinsic` is added at runtime UNLESS --extrinsic_warm_start gui: with the
    # unattended `droid` warm start the stage is a coarse+fine CMA-ES fit, which is
    # GPU work (10.6 s on GPU vs 159.6 s on CPU, measured), so it belongs in the
    # pool. It is excluded for `gui` because that blocks for a human on a fixed
    # port, and holding a GPU token through that wait would starve sam3/propainter.
    # (The old exclusion also cited a CPU-side "overlap measurement" -- that was the
    # pool scoring, which no longer exists: every episode now gets its own fit.)
    {"sam3", "propainter", "fit_cei", "align", "render"}
)


# ────────────────────────────────────────────────────────────────────
# GPU discovery
# ────────────────────────────────────────────────────────────────────

def _nvidia_smi_count() -> int:
    """Number of GPUs reported by ``nvidia-smi -L`` (0 if unavailable)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return 0
    try:
        out = subprocess.run(
            [exe, "-L"], capture_output=True, text=True, timeout=10, check=False
        )
    except Exception:
        return 0
    return sum(1 for line in out.stdout.splitlines() if line.strip().startswith("GPU "))


def detect_gpu_tokens(explicit: Optional[list] = None) -> list[str]:
    """Return the GPU *tokens* to schedule over, as strings.

    A token is whatever should be assigned to a child's ``CUDA_VISIBLE_DEVICES``
    to pin it to one physical GPU — an ordinal (``"0"``) or a UUID. Priority:

      1. ``explicit`` (the ``--gpus`` flag / config) — used verbatim.
      2. ``CUDA_VISIBLE_DEVICES`` in the orchestrator's env — the pipeline is
         already constrained to those physical devices, so we schedule over
         exactly them (each child then re-pins to a single one).
      3. ``nvidia-smi -L`` device count -> ``["0", "1", ...]``.
      4. no GPU visible -> ``[]`` (scheduler becomes a transparent no-op and
         children inherit the ambient environment, i.e. CPU / default device).

    Tokens are de-duplicated (order-preserving); the disabling sentinel ``-1``
    and empty entries are dropped.
    """
    def _clean(tokens: list[str]) -> list[str]:
        seen: dict[str, None] = {}
        for t in tokens:
            s = str(t).strip()
            if s == "" or s == "-1":
                continue
            seen.setdefault(s, None)
        return list(seen.keys())

    if explicit:
        return _clean(list(explicit))

    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd is not None and cvd.strip() != "":
        toks = _clean(cvd.split(","))
        return toks  # may legitimately be [] if it was only "-1"

    n = _nvidia_smi_count()
    if n > 0:
        return [str(i) for i in range(n)]
    return []


# ────────────────────────────────────────────────────────────────────
# GPU scheduler
# ────────────────────────────────────────────────────────────────────

class GpuScheduler:
    """Async pool that assigns GPU tokens to jobs (least-loaded first).

    Total concurrency is ``len(tokens) * jobs_per_gpu`` (a global semaphore);
    within that budget each :meth:`acquire` picks the currently least-loaded GPU
    so a burst of same-stage jobs spreads across cards. When ``tokens`` is empty
    the scheduler is *disabled*: :meth:`acquire` returns ``None`` immediately and
    imposes no cap, so behaviour matches a plain (GPU-less / ambient-env) run.
    """

    def __init__(self, tokens: list[str], jobs_per_gpu: int = 1):
        self.tokens: list[str] = list(tokens)
        self.jobs_per_gpu: int = max(1, int(jobs_per_gpu))
        self._load: dict[str, int] = {t: 0 for t in self.tokens}
        self._lock = asyncio.Lock()
        self._cap: Optional[asyncio.Semaphore] = (
            asyncio.Semaphore(self.capacity) if self.tokens else None
        )

    @property
    def enabled(self) -> bool:
        return bool(self.tokens)

    @property
    def capacity(self) -> int:
        """Max concurrent GPU jobs (0 when disabled)."""
        return len(self.tokens) * self.jobs_per_gpu

    async def acquire(self) -> Optional[str]:
        """Block until a GPU slot is free, then return the assigned token
        (``None`` when the scheduler is disabled)."""
        if not self.tokens or self._cap is None:
            return None
        await self._cap.acquire()
        async with self._lock:
            token = min(self._load, key=lambda t: self._load[t])
            self._load[token] += 1
        return token

    async def release(self, token: Optional[str]) -> None:
        """Return a previously-acquired token to the pool."""
        if token is None or self._cap is None:
            return
        async with self._lock:
            if self._load.get(token, 0) > 0:
                self._load[token] -= 1
        self._cap.release()

    @contextlib.asynccontextmanager
    async def slot(self):
        """``async with scheduler.slot() as token:`` — acquire for the block."""
        token = await self.acquire()
        try:
            yield token
        finally:
            await self.release(token)

    def describe(self) -> str:
        return describe_gpus(self.tokens, self.jobs_per_gpu)


def describe_gpus(tokens: list, jobs_per_gpu: int) -> str:
    """One-line human summary of a GPU schedule (no event loop needed, so it is
    safe to call from synchronous code such as the dry-run summary)."""
    jpg = max(1, int(jobs_per_gpu))
    if not tokens:
        return "GPU scheduler: disabled (no GPU visible; ambient env)"
    toks = ", ".join(str(t) for t in tokens)
    return (f"GPU scheduler: {len(tokens)} GPU(s) [{toks}] "
            f"x {jpg} job(s)/GPU = capacity {len(tokens) * jpg}")


# ────────────────────────────────────────────────────────────────────
# Adaptive per-stage concurrency limits
# ────────────────────────────────────────────────────────────────────

def adaptive_limit(explicit: Optional[int], capacity: int) -> int:
    """Resolve a per-stage concurrency limit.

    ``explicit`` (from ``--limit_<stage>`` or the YAML config) always wins when
    provided. Otherwise a GPU-bound stage defaults to the scheduler
    ``capacity`` (so multi-GPU is exploited with no tuning), clamped to at least
    ``1`` so a GPU-less run still runs one at a time.
    """
    if explicit is not None:
        return max(1, int(explicit))
    return max(1, int(capacity))


# ────────────────────────────────────────────────────────────────────
# Multi-node context (episode sharding)
# ────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class NodeContext:
    """This process's place in a multi-node run.

    ``rank`` is 0-based in ``[0, world)``; ``world`` is the number of
    cooperating nodes. ``world == 1`` is the single-node default. ``source``
    records where the values came from (for logging)."""

    rank: int = 0
    world: int = 1
    source: str = "single"

    @property
    def is_distributed(self) -> bool:
        return self.world > 1

    @property
    def is_primary(self) -> bool:
        """Rank 0 owns the one-time shared prep (e.g. the extrinsic fit)."""
        return self.rank == 0

    def shard(self, episodes: list[str]) -> list[str]:
        """This node's disjoint, strided slice of ``episodes``.

        Strided (``episodes[rank::world]``) rather than contiguous blocks so
        uneven per-episode cost averages out across nodes. Note ``episodes[0]``
        always lands on rank 0, which is where the shared prep runs."""
        if self.world <= 1:
            return list(episodes)
        return list(episodes[self.rank :: self.world])

    def describe(self) -> str:
        if not self.is_distributed:
            return "node: single (world=1)"
        role = "primary" if self.is_primary else "worker"
        return (f"node: rank {self.rank}/{self.world} ({role}) "
                f"[detected via {self.source}]")


def rank_exit_barrier(barrier_dir: Path, node: NodeContext, *,
                      timeout: float = 86400.0, poll: float = 15.0,
                      log=print, _clock=time.monotonic) -> bool:
    """Publish "this rank is done" and block until every rank has done the same.

    WHY THIS EXISTS
    ---------------
    Nodes are independent by design -- each runs the same idempotent orchestrator over
    ``episodes[rank::world]`` and coordinates only through the filesystem -- so they
    finish at different times, because a shard's cost depends on the episodes in it.

    That is fine until the *job scheduler* draws a conclusion from it. On a measured
    8-node run, two ranks finished their shards, exited 0, and the job was immediately
    marked ``succeed`` and the other **six pods Terminated mid-render**. 951 composites
    were lost, and the run reported success while doing so -- the most expensive kind of
    failure, because nothing looks wrong. Rank 0's own logs showed 645 of 653 renders
    succeeded and the remaining 8 cut off mid-sentence at "offloading render to resident
    worker": jobs in flight when the pod died. Nothing had failed. The run was truncated.

    Because ``--order stage`` walks targets in list order, the loss always lands on the
    LAST entries of ``pipeline.stream.targets``, which is why it looked like those
    embodiments were broken rather than like the clock running out.

    So a rank that finishes early must not exit early. It marks itself done and waits,
    which keeps its pod alive and denies the scheduler the premature exit it was reading
    as completion.

    COST, STATED PLAINLY
    --------------------
    A waiting rank holds its GPUs idle. That is deliberate: idle GPUs are recoverable,
    truncated output is not, and the alternative -- exiting -- destroys the other ranks'
    work. The real fix for the idling is to make shards finish together (work stealing
    across ranks), which is a larger change; this makes the failure mode safe first.

    ``timeout`` defaults to 24 h rather than the 2 h used for the extrinsic barrier: a
    render phase can legitimately run for many hours, and a barrier that expires while
    peers are still working would reintroduce exactly the bug it exists to prevent. On
    expiry it returns False and lets the caller exit -- a hung peer must not block a run
    forever.

    ``barrier_dir`` must be keyed by run id (the launcher already keys its rank-election
    dir by ``SPACES_RUN_ID``), because markers left by a previous run would satisfy the
    barrier instantly.
    """
    barrier_dir = Path(barrier_dir)
    try:
        barrier_dir.mkdir(parents=True, exist_ok=True)
        mine = barrier_dir / f"rank{node.rank}.done"
        mine.write_text(f"rank {node.rank} of {node.world} finished\n")
    except OSError as exc:
        # Never fail a completed run because the barrier could not be written; the
        # work is already on disk. Just say so and let the process exit.
        log(f"[stream] rank-exit barrier unavailable ({exc}); exiting without waiting")
        return False
    if not node.is_distributed:
        return True

    def _seen() -> int:
        try:
            return len({p.name for p in barrier_dir.glob("rank*.done")})
        except OSError:
            return 0

    t0 = _clock()
    waited_msg = 0.0
    while True:
        n = _seen()
        if n >= node.world:
            el = _clock() - t0
            log(f"[stream] all {node.world} rank(s) finished; exiting together "
                f"(waited {el:.0f}s)")
            return True
        el = _clock() - t0
        if el > timeout:
            log(f"[stream] rank-exit barrier TIMED OUT after {el:.0f}s with {n} of "
                f"{node.world} rank(s) done. Exiting anyway — a hung peer must not "
                f"block the run. Check for missing render output on disk.")
            return False
        if el - waited_msg >= 300.0 or waited_msg == 0.0:
            waited_msg = el
            log(f"[stream] shard done; holding this rank alive so the job is not marked "
                f"complete while peers render ({n}/{node.world} done, {el:.0f}s)")
        time.sleep(poll)


def _mk_node(rank: int, world: int, source: str) -> NodeContext:
    world = max(1, int(world))
    rank = int(rank)
    if rank < 0 or rank >= world:
        raise ValueError(
            f"node_rank {rank} out of range for num_nodes {world} (expected 0..{world - 1})"
        )
    return NodeContext(rank=rank, world=world, source=source)


def detect_node_context(
    rank: Optional[int] = None,
    world: Optional[int] = None,
    env: Optional[dict] = None,
) -> NodeContext:
    """Resolve the :class:`NodeContext`, adaptively.

    Priority (first that applies wins):

      1. explicit ``rank`` / ``world`` (the ``--node_rank`` / ``--num_nodes``
         flags). Either may be given alone (missing one defaults to 0 / 1).
      2. ``SPACES_NUM_NODES`` / ``SPACES_NODE_RANK`` — our own unambiguous env vars.
      3. Slurm node-level vars ``SLURM_NNODES`` / ``SLURM_NODEID``.
      4. OpenMPI ``OMPI_COMM_WORLD_SIZE`` / ``OMPI_COMM_WORLD_RANK``.
      5. single node (rank 0, world 1).
    """
    if world is not None or rank is not None:
        return _mk_node(rank if rank is not None else 0,
                        world if world is not None else 1,
                        "cli")

    e = os.environ if env is None else env

    if e.get("SPACES_NUM_NODES"):
        return _mk_node(int(e.get("SPACES_NODE_RANK", "0")),
                        int(e["SPACES_NUM_NODES"]), "env:SPACES")

    if e.get("SLURM_NNODES") and e.get("SLURM_NODEID") is not None:
        return _mk_node(int(e["SLURM_NODEID"]), int(e["SLURM_NNODES"]), "env:slurm")

    if e.get("OMPI_COMM_WORLD_SIZE"):
        return _mk_node(int(e.get("OMPI_COMM_WORLD_RANK", "0")),
                        int(e["OMPI_COMM_WORLD_SIZE"]), "env:openmpi")

    return NodeContext()
