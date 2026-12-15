#!/usr/bin/env python3
"""Copy DROID's ``current_task`` into the CEI episode JSONs as ``task_instruction``.

    # dry run over the default raw root (data/droid)
    python scripts/add_task_instruction.py
    python scripts/add_task_instruction.py --raw_root data/droid --apply
    python scripts/add_task_instruction.py --workers 96 --apply

Source is each raw episode's ``metadata_*.json`` (``current_task``); destination is
the episode JSON in the deliverable tree,
``<raw_root>_cei_final/<target>/<ep>/<inner>/<inner>.json``.

WRITES BOTH THE FINAL AND THE ALIGNED JSON, and that is the point rather than an
extra. ``_finalize_episode`` builds the deliverable by copying
``<intermediate>/<ep>/<inner>/aligned/<target>/<inner>.json`` over the final one, so a
field added only to the final copy is silently reverted the next time finalize runs
for that episode -- which happens on every resume. Patching the aligned source too
makes it durable, and future finalizes carry it for free. ``--final_only`` /
``--aligned_only`` if you really want one side.

A NOTE ON WHAT ``current_task`` ACTUALLY IS, because calling it an instruction
oversells it. Measured over 58,814 episodes: 87% of the values are the task-CATEGORY
PROMPT the operator was shown, not a description of the episode -- e.g. "Move object
into or out of container (ex: drawer, clothes hamper, plate, trashcan)", which 10,922
episodes share -- and a further 8% are open-ended ("Do any two tasks consecutively"),
which say nothing at all. Only ~13% is freeform text the operator typed. So each
record also gets ``task_instruction_kind`` (``freeform`` | ``menu_prompt`` |
``open_ended``) so a consumer can filter rather than discovering this the hard way;
``--no_kind`` omits it. The real per-episode language annotations are a separate
download (three paraphrases for 75k episodes, keyed by episode ID).

Dry run unless ``--apply``, since this rewrites deliverables on a shared volume.
Writes are atomic (tmp + rename): these JSONs are ~400 KB and a torn write on a
network mount would destroy a deliverable, and re-runs are idempotent -- an episode
that already carries the field is left alone unless ``--overwrite``.

EVERY PHASE IS CONCURRENT, because on a network mount this job is pure latency, not
bytes -- the same lesson as other bulk passes on a network mount, where threading
took it from 56 hours to 18 minutes. Three things differ from the obvious
implementation, all about issuing fewer round-trips or issuing them at once:

* episode discovery walked ``raw.iterdir()`` and then each episode's ``iterdir()``
  serially -- ~20k sequential round-trips per root before any work began. Threaded.
* destinations were found with a deep glob (``*/*/*/*.json``), which readdirs every
  target, episode and inner directory in turn. The layout is deterministic, so paths
  are CONSTRUCTED from the episode list and the (tiny) target list, and only their
  existence is checked -- concurrently. Far fewer round-trips than a recursive walk.
* the roots were processed one after another. The work list is now built across all
  roots first and patched from a single pool, so five datasets saturate the same
  threads as one.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

DEFAULT_RAW_ROOTS = ["data/droid"]


def classify(task: str) -> str:
    """``freeform`` | ``menu_prompt`` | ``open_ended`` -- see the module docstring."""
    t = task.strip()
    if t.startswith("Do any") or t.startswith("Do anything"):
        return "open_ended"
    if "(ex:" in t or re.search(r"\n\s*Suggested tasks?:", t):
        return "menu_prompt"
    return "freeform"


def read_current_task(ep_dir: Path) -> "str | None":
    """``current_task`` from an episode's metadata sidecar, or None."""
    hits = sorted(glob.glob(str(ep_dir / "metadata_*.json")))
    if not hits:
        return None
    try:
        blob = json.loads(Path(hits[0]).read_text())
    except Exception:
        return None
    t = blob.get("current_task")
    t = str(t).strip() if t is not None else ""
    return t or None


def patch(path: Path, task: str, kind: "str | None", *,
          overwrite: bool, apply: bool) -> str:
    """Add the field to one episode JSON. Returns 'written'|'skipped'|'failed'."""
    try:
        blob = json.loads(path.read_text())
    except Exception as exc:
        print(f"  FAILED to read {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return "failed"
    if blob.get("task_instruction") is not None and not overwrite:
        return "skipped"
    if not apply:
        return "written"
    blob["task_instruction"] = task
    if kind is not None:
        blob["task_instruction_kind"] = kind
    try:
        # Atomic: a half-written 400 KB deliverable is worse than an unpatched one.
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(json.dumps(blob))
        tmp.replace(path)
    except Exception as exc:
        print(f"  FAILED to write {path}: {type(exc).__name__}: {exc}", file=sys.stderr)
        return "failed"
    return "written"


def discover_episodes(raw: Path, pool: cf.ThreadPoolExecutor) -> dict:
    """``{outer_name: inner_dir}`` for a raw root, probed concurrently."""
    try:
        outers = sorted(q for q in raw.iterdir()
                        if q.is_dir() and not q.name.startswith("_"))
    except OSError:
        return {}

    def first_inner(outer: Path):
        try:
            for inner in sorted(outer.iterdir()):
                if inner.is_dir():
                    return outer.name, inner
        except OSError:
            pass
        return outer.name, None

    return {n: d for n, d in pool.map(first_inner, outers) if d is not None}


def final_targets(raw: Path, explicit: "list | None") -> set:
    """Embodiments present in the DELIVERABLE tree. One cheap listing.

    Exact for the final side: ``<final>/<target>/`` IS the full set there.
    """
    if explicit:
        return set(explicit)
    final_root = Path(f"{raw}_cei_final")
    if not final_root.is_dir():
        return set()
    return {q.name for q in final_root.iterdir() if q.is_dir()}


def aligned_targets(inter_root: Path, ep: str, inner: str) -> set:
    """Embodiments this episode has an aligned trajectory for.

    Read per episode rather than inferred from the final tree's target list: an
    embodiment can be aligned but not yet delivered (align is phase 5, render/finalize
    phase 6), and constructing paths from the final list silently missed those -- it
    found 9 destinations where the exhaustive walk found 15. One readdir per episode,
    issued on the pool, is both exact and still far cheaper than a deep recursive glob
    doing the same readdirs serially.
    """
    ad = inter_root / ep / inner / "aligned"
    try:
        return {q.name for q in ad.iterdir() if q.is_dir()}
    except OSError:
        return set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_root", nargs="+", default=DEFAULT_RAW_ROOTS,
                    help="raw DROID roots; the CEI trees are derived as "
                         "<raw_root>_cei_final and <raw_root>_cei_intermediate. "
                         "Missing roots are skipped with a warning.")
    ap.add_argument("--targets", nargs="*", default=None,
                    help="only these embodiments (default: every one present)")
    ap.add_argument("--final_only", action="store_true",
                    help="patch only the deliverable (NOT durable: finalize re-copies "
                         "the aligned JSON over it on the next resume)")
    ap.add_argument("--aligned_only", action="store_true",
                    help="patch only the aligned source (durable, but existing "
                         "deliverables keep the old content until re-finalized)")
    ap.add_argument("--no_kind", action="store_true",
                    help="do not add task_instruction_kind")
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing task_instruction")
    ap.add_argument("--workers", type=int,
                    default=int(os.environ.get("SPACES_TASKINSTR_WORKERS", "64")),
                    help="threads for discovery, reads and writes. This job is "
                         "latency-bound on a network mount, so more helps well past "
                         "the core count; $SPACES_TASKINSTR_WORKERS also sets it.")
    ap.add_argument("--apply", action="store_true",
                    help="actually write (without this it is a dry run)")
    # some wrappers always inject this; accept and ignore.
    ap.add_argument("--intermediate_root", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.final_only and a.aligned_only:
        print("FATAL: --final_only and --aligned_only are mutually exclusive",
              file=sys.stderr)
        return 1

    roots = [Path(r) for r in a.raw_root]
    for r in [r for r in roots if not r.is_dir()]:
        print(f"WARNING: {r} is not a directory — skipped", file=sys.stderr)
    roots = [r for r in roots if r.is_dir()]
    if not roots:
        print("FATAL: none of the given raw roots exist", file=sys.stderr)
        return 1

    t0 = time.monotonic()
    pool = cf.ThreadPoolExecutor(max_workers=a.workers)
    print(f"workers: {a.workers}   roots: {len(roots)}", flush=True)
    try:
        # ── 1. discover episodes in every root ──────────────────────────────
        per_root: dict = {}
        for raw in roots:
            per_root[raw] = discover_episodes(raw, pool)
            print(f"  {str(raw):28s} {len(per_root[raw]):6d} episode(s)", flush=True)

        # ── 2. read every sidecar, all roots at once ────────────────────────
        read_jobs = [(raw, ep, inner)
                     for raw, eps in per_root.items() for ep, inner in eps.items()]
        tasks: dict = {}
        no_task: list = []
        for (raw, ep, _), task in zip(
                read_jobs, pool.map(lambda w: read_current_task(w[2]), read_jobs)):
            if task:
                tasks[(raw, ep)] = task
            else:
                no_task.append(f"{raw.name}/{ep}")
        print(f"  current_task: {len(tasks)} usable of {len(read_jobs)} sidecar(s)"
              f"{f', {len(no_task)} missing' if no_task else ''}"
              f"   [{time.monotonic() - t0:.1f}s]", flush=True)

        # ── 3. construct destinations, check existence concurrently ─────────
        # The final side's target list is exact from one listing. The aligned side is
        # read per episode (threaded) because an embodiment can be aligned but not yet
        # delivered, and inferring it from the final list silently dropped those.
        candidates = []
        for raw, eps in per_root.items():
            final_root = Path(f"{raw}_cei_final")
            inter_root = Path(f"{raw}_cei_intermediate")
            live = [(ep, inner) for ep, inner in eps.items() if (raw, ep) in tasks]

            if not a.aligned_only:
                for tgt in sorted(final_targets(raw, a.targets)):
                    for ep, inner in live:
                        candidates.append((raw, ep, final_root / tgt / ep /
                                           inner.name / f"{inner.name}.json"))
            if not a.final_only:
                al = pool.map(lambda w: aligned_targets(inter_root, w[0], w[1].name),
                              live)
                for (ep, inner), tgts in zip(live, al):
                    if a.targets:
                        tgts = tgts & set(a.targets)
                    for tgt in sorted(tgts):
                        candidates.append((raw, ep, inter_root / ep / inner.name /
                                           "aligned" / tgt / f"{inner.name}.json"))
        dests = [(raw, ep, pth) for (raw, ep, pth), ok
                 in zip(candidates, pool.map(lambda c: c[2].is_file(), candidates))
                 if ok]
        print(f"  destinations: {len(dests)} present of {len(candidates)} candidate(s)"
              f"   [{time.monotonic() - t0:.1f}s]", flush=True)

        # ── 4. patch everything from one pool ───────────────────────────────
        kinds: dict = {}
        work = []
        for raw, ep, pth in dests:
            task = tasks[(raw, ep)]
            k = classify(task)
            kinds[k] = kinds.get(k, 0) + 1
            work.append((pth, task, None if a.no_kind else k))
        totals = {"written": 0, "skipped": 0, "failed": 0}
        done = 0
        for out in pool.map(lambda w: patch(w[0], w[1], w[2],
                                            overwrite=a.overwrite, apply=a.apply),
                            work):
            totals[out] += 1
            done += 1
            if done % 20000 == 0:
                el = time.monotonic() - t0
                print(f"  ... {done}/{len(work)}  {done / max(el, 1e-9) * 60:.0f}/min",
                      flush=True)
    finally:
        pool.shutdown(wait=True)

    el = time.monotonic() - t0
    print(f"\ntotal: {totals['written']} written, {totals['skipped']} already had it, "
          f"{totals['failed']} failed   in {el / 60:.1f} min")
    if kinds:
        n = sum(kinds.values())
        print("task_instruction_kind distribution over the patched records:")
        for k, c in sorted(kinds.items(), key=lambda x: -x[1]):
            print(f"   {k:12s} {c:7d}  {100 * c / n:5.1f}%")
        if kinds.get("freeform", 0) < n:
            print("   NOTE: only 'freeform' is a per-episode description; the rest are "
                  "the operator's menu selection. Filter on task_instruction_kind.")
    if no_task:
        print(f"\n{len(no_task)} episode(s) had no usable current_task, e.g. "
              f"{', '.join(no_task[:5])}")
    if not a.apply:
        print("\nDRY RUN — nothing written. Re-run with --apply.")
    return 1 if totals["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
