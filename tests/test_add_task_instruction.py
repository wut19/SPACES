#!/usr/bin/env python
"""add_task_instruction: parallel discovery finds what an exhaustive walk would.

Regression target. Making the pass concurrent meant replacing a deep recursive glob
(``*/*/*/*.json``, which readdirs every target, episode and inner dir SERIALLY) with
deterministic path construction plus threaded existence checks. The first attempt
built the aligned-side paths from the FINAL tree's target list, and silently found 9
destinations where the walk found 15: an embodiment can be aligned but not yet
delivered, because align is phase 5 and finalize is phase 6. Under-discovery is the
dangerous failure here -- it looks like success and just quietly skips episodes.

So this pins the invariant directly: whatever the concurrent discovery returns must
equal the exhaustive walk, on a fixture that deliberately contains an
aligned-but-not-delivered embodiment.

Also covers the durability property the script exists for: finalize rebuilds the
deliverable by copying the aligned JSON over it, so patching only the final copy is
reverted on the next resume.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]

_spec = importlib.util.spec_from_file_location(
    "add_task_instruction", _REPO_ROOT / "scripts" / "add_task_instruction.py")
ati = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ati)

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _fixture(tmp: Path):
    """raw + final + intermediate trees.

    ``delivered`` is aligned AND delivered; ``aligned_only`` is aligned but NOT
    delivered -- the case the first parallel implementation dropped.
    """
    raw = tmp / "droid"
    final = tmp / "droid_cei_final"
    inter = tmp / "droid_cei_intermediate"
    eps = {"Ep_A": 200, "Ep_B": 300}
    for ep in eps:
        d = raw / ep / ep
        d.mkdir(parents=True)
        (d / f"metadata_LAB+u+{ep}.json").write_text(json.dumps(
            {"current_task": "drop yellow block into blue cup" if ep == "Ep_A"
                             else "Move object into or out of container (ex: drawer)"}))
        for tgt in ("delivered", "aligned_only"):
            ad = inter / ep / ep / "aligned" / tgt
            ad.mkdir(parents=True)
            (ad / f"{ep}.json").write_text(json.dumps({"format": "cei", "frames": []}))
        fd = final / "delivered" / ep / ep          # only 'delivered' is in final
        fd.mkdir(parents=True)
        (fd / f"{ep}.json").write_text(json.dumps({"format": "cei", "frames": []}))
    return raw, final, inter


def _exhaustive(final: Path, inter: Path) -> set:
    """What a recursive walk would find -- the ground truth."""
    out = set()
    for p in final.glob("*/*/*/*.json"):
        if p.stem == p.parent.name:
            out.add(p.resolve())
    for p in inter.glob("*/*/aligned/*/*.json"):
        if p.stem == p.parent.parent.parent.name:
            out.add(p.resolve())
    return out


def _discovered(raw: Path, argv: list) -> set:
    """What the script actually patches, captured via --apply on the fixture."""
    import io
    import contextlib
    buf = io.StringIO()
    old = sys.argv
    sys.argv = ["add_task_instruction.py", "--raw_root", str(raw), "--apply"] + argv
    try:
        with contextlib.redirect_stdout(buf):
            ati.main()
    finally:
        sys.argv = old
    # the patched files are exactly those that now carry the field
    out = set()
    for tree in (Path(f"{raw}_cei_final"), Path(f"{raw}_cei_intermediate")):
        for p in tree.rglob("*.json"):
            try:
                if json.loads(p.read_text()).get("task_instruction"):
                    out.add(p.resolve())
            except Exception:
                pass
    return out


def test_matches_exhaustive_walk() -> None:
    print("[test] concurrent discovery == exhaustive walk (incl. aligned-not-delivered)")
    with tempfile.TemporaryDirectory() as t:
        raw, final, inter = _fixture(Path(t))
        want = _exhaustive(final, inter)
        got = _discovered(raw, [])
        check(want, f"fixture has destinations to find ({len(want)})")
        check(got == want,
              f"found every destination the walk finds ({len(got)} vs {len(want)})")
        # the specific regression: the aligned-only embodiment must be in there
        check(any("aligned_only" in str(p) for p in got),
              "an embodiment that is aligned but NOT delivered is still patched")


def test_kind_classification() -> None:
    print("[test] task_instruction_kind separates typed text from the menu")
    check(ati.classify("drop yellow block into blue cup") == "freeform",
          "operator-typed text -> freeform")
    check(ati.classify("Move object into or out of container (ex: drawer)")
          == "menu_prompt", "category prompt with examples -> menu_prompt")
    check(ati.classify("Do any two tasks consecutively") == "open_ended",
          "open-ended prompt -> open_ended")


def test_durable_through_finalize() -> None:
    print("[test] the field survives finalize re-copying aligned over final")
    with tempfile.TemporaryDirectory() as t:
        raw, final, inter = _fixture(Path(t))
        _discovered(raw, [])
        src = inter / "Ep_A" / "Ep_A" / "aligned" / "delivered" / "Ep_A.json"
        dst = final / "delivered" / "Ep_A" / "Ep_A" / "Ep_A.json"
        dst.write_text(src.read_text())        # what _finalize_episode does
        check(json.loads(dst.read_text()).get("task_instruction") is not None,
              "aligned source carries it, so a re-finalize cannot revert it")


def test_idempotent_and_preserves_content() -> None:
    print("[test] re-run writes nothing and existing keys survive")
    with tempfile.TemporaryDirectory() as t:
        raw, final, inter = _fixture(Path(t))
        dst = final / "delivered" / "Ep_A" / "Ep_A" / "Ep_A.json"
        dst.write_text(json.dumps({"format": "cei", "frames": [1, 2, 3],
                                   "target_embodiment": "delivered"}))
        _discovered(raw, [])
        blob = json.loads(dst.read_text())
        check(blob.get("frames") == [1, 2, 3] and blob.get("target_embodiment"),
              "pre-existing keys are preserved")
        before = dst.read_text()
        _discovered(raw, [])
        check(dst.read_text() == before, "a second run leaves the file byte-identical")


def main() -> int:
    test_matches_exhaustive_walk()
    test_kind_classification()
    test_durable_through_finalize()
    test_idempotent_and_preserves_content()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
