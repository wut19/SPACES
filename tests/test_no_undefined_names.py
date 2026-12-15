#!/usr/bin/env python
"""No undefined names anywhere in ``src/spaces`` (CPU, no GPU deps, ~1 s).

Why this test exists. A missing ``import sys`` shipped in ``cei.align_dataset`` on a
branch that only runs when exactly ONE of the two embodiments declares contact
groups. Every local test used the leaphand pair, where BOTH sides declare them, so
the branch was never executed here -- and on the cluster it took out the alignment
for all four non-leaphand targets, 772 episodes, before anyone looked. The stage
merely reported ``rc=1``.

An import-time check would not have caught it either: the name resolves fine until
the branch runs. So the check has to be static, and pyflakes' F821 is exactly it.

Deliberately narrow: undefined names are the only FAILURE. Unused imports are printed
but do not fail -- several pre-date this test, and turning a correctness gate into a
style gate is how it ends up disabled.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src" / "spaces"
# Vendored third-party code is not ours to lint.
_SKIP = ("thirdparty",)

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def _pyflakes(paths: list[str]) -> list[str]:
    try:
        out = subprocess.run([sys.executable, "-m", "pyflakes", *paths],
                             capture_output=True, text=True, timeout=300)
    except FileNotFoundError:                              # pragma: no cover
        print("SKIP: pyflakes not installed (pip install pyflakes)", file=sys.stderr)
        raise SystemExit(0)
    if "No module named" in out.stderr:
        print("SKIP: pyflakes not installed (pip install pyflakes)", file=sys.stderr)
        raise SystemExit(0)
    return [ln for ln in (out.stdout + out.stderr).splitlines() if ln.strip()]


def test_no_undefined_names() -> None:
    print("[test] no undefined names in src/spaces (pyflakes F821)")
    files = [str(p) for p in sorted(_SRC.rglob("*.py"))
             if not any(s in p.parts for s in _SKIP)]
    check(len(files) > 20, f"found {len(files)} module(s) to check")
    lines = _pyflakes(files)

    undefined = [ln for ln in lines if "undefined name" in ln]
    if undefined:
        for ln in undefined:
            print(f"     {ln}")
    check(not undefined,
          f"no undefined names ({len(undefined)} found — a NameError waiting for the "
          f"branch that reaches it)")

    # Reported, NOT asserted. There are pre-existing unused imports, and turning a
    # correctness gate into a style gate is how it ends up disabled. A stale import is
    # still worth seeing, since it is one way a name quietly stops being defined.
    unused = [ln for ln in lines if "imported but unused" in ln]
    if unused:
        print(f"  note: {len(unused)} unused import(s) (not a failure):")
        for ln in unused[:8]:
            print(f"     {ln.split('/')[-1]}")


def test_align_dataset_imports_sys() -> None:
    """The specific regression: align_dataset writes warnings to sys.stderr."""
    print("[test] cei.align_dataset imports what its warning paths use")
    src = (_SRC / "cei" / "align_dataset.py").read_text()
    uses_sys = "sys." in src
    check(not uses_sys or "\nimport sys\n" in src,
          "align_dataset imports sys (it writes to sys.stderr)")


def main() -> int:
    test_no_undefined_names()
    test_align_dataset_imports_sys()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
