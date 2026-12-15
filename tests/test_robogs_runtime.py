#!/usr/bin/env python
"""ensure_pycolmap repairs a pycolmap-less env, for us and for children (CPU).

Regression target. All 62 renders of a batch4 run died within ~9s with

    ModuleNotFoundError: No module named 'pycolmap'

which takes out the resident RoboGS worker AND the per-episode subprocess fallback
together, because both import robogs/runner.py -- so it reads like a render bug and is
not one. Confirmed the cause in the container: only pycolmap was missing, and the
image ships setuptools 59.6.0, exactly the version the venv installer documents as
silently building the vendored fork into a nameless empty UNKNOWN wheel.

the streaming orchestrator already had a PYTHONPATH fallback, but it only helps runs
launched through that script -- and this run was not. So the repair has to live next to
the code that needs it.

The child-process half is the part worth pinning: the render path spawns
robogs/4drender.py, so fixing only our own sys.path would leave the child exactly as
broken.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO_ROOT / "src"))

_passed = 0


def check(cond: bool, msg: str) -> None:
    global _passed
    if cond:
        _passed += 1
        print(f"  ok: {msg}")
    else:
        raise AssertionError(msg)


def test_vendored_fork_is_pure_python() -> None:
    """The whole approach rests on this: no build step needed."""
    print("[test] the vendored fork provides SceneManager as pure Python")
    sm = _REPO_ROOT / "thirdparty" / "pycolmap" / "pycolmap" / "scene_manager.py"
    check(sm.is_file(), f"{sm.relative_to(_REPO_ROOT)} exists")
    check("class SceneManager" in sm.read_text(),
          "it defines SceneManager, the symbol robogs imports")


def test_repairs_a_broken_pycolmap() -> None:
    """Simulate the documented failure: a pycolmap that imports but has no SceneManager.

    That is precisely the ``UNKNOWN-0.0.0`` wheel setuptools <61 produces from the
    vendored fork, and the image ships setuptools 59.6.0. Checking the SYMBOL rather
    than the module is what makes this detectable, and prepending the vendored path is
    what makes it fixable -- appending would lose to the broken install.
    """
    print("[test] ensure_pycolmap repairs a pycolmap that lacks SceneManager")
    import tempfile
    vendored = _REPO_ROOT / "thirdparty" / "pycolmap"
    with tempfile.TemporaryDirectory() as td:
        broken = Path(td) / "pycolmap"
        broken.mkdir()
        (broken / "__init__.py").write_text("# empty, like an UNKNOWN-0.0.0 wheel\n")
        prog = f'''
import sys, os
sys.path.insert(0, {td!r})            # the BROKEN pycolmap shadows everything
sys.path.insert(0, {str(_REPO_ROOT / "src")!r})
try:
    from pycolmap import SceneManager
    print("PRE:available")
except Exception:
    print("PRE:broken")
from spaces.rendering.robogs_runtime import ensure_pycolmap
print("POST:", "ok" if ensure_pycolmap(verbose=False) else "fail")
print("PYTHONPATH_HAS_VENDORED:",
      {str(vendored)!r} in (os.environ.get("PYTHONPATH") or "").split(os.pathsep))
'''
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        out = subprocess.run([sys.executable, "-c", prog], capture_output=True,
                             text=True, env=env, cwd=str(_REPO_ROOT))
        txt = out.stdout
        check("PRE:broken" in txt,
              f"the fixture really does break the import first ({txt.splitlines()[:1]})")
        check("POST: ok" in txt,
              f"SceneManager is importable after the repair ({txt.strip()!r})")
        check("PYTHONPATH_HAS_VENDORED: True" in txt,
              "the vendored path is exported to PYTHONPATH, so a CHILD inherits it")


def test_noop_when_already_working() -> None:
    print("[test] ensure_pycolmap is a no-op when pycolmap already works")
    from spaces.rendering.robogs_runtime import ensure_pycolmap
    before = os.environ.get("PYTHONPATH", "")
    check(ensure_pycolmap(verbose=False), "reports available")
    check(os.environ.get("PYTHONPATH", "") == before,
          "leaves PYTHONPATH untouched rather than growing it on every call")


def test_child_process_inherits() -> None:
    """The render path spawns 4drender.py -- the child must be able to import it.

    This is the half a sys.path-only fix would miss entirely.
    """
    print("[test] a child spawned after the repair can import pycolmap")
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        broken = Path(td) / "pycolmap"
        broken.mkdir()
        (broken / "__init__.py").write_text("# empty\n")
        prog = f'''
import sys, os, subprocess
sys.path.insert(0, {td!r})
sys.path.insert(0, {str(_REPO_ROOT / "src")!r})
from spaces.rendering.robogs_runtime import ensure_pycolmap
ensure_pycolmap(verbose=False)
# The child gets a fresh interpreter; it can only work via inherited PYTHONPATH.
r = subprocess.run([sys.executable, "-c",
                    "from pycolmap import SceneManager; print('CHILD_OK')"],
                   capture_output=True, text=True)
print(r.stdout.strip() or r.stderr.strip()[-120:])
'''
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        out = subprocess.run([sys.executable, "-c", prog], capture_output=True,
                             text=True, env=env, cwd=str(_REPO_ROOT))
        check("CHILD_OK" in out.stdout,
              f"the child imported SceneManager ({out.stdout.strip()[:90]!r})")


def test_wired_into_both_render_paths() -> None:
    """Both the subprocess render and the resident worker must repair before use."""
    print("[test] both render entry points call ensure_pycolmap")
    re_src = (_REPO_ROOT / "src/spaces/rendering/render_embodiment.py").read_text()
    rw_src = (_REPO_ROOT / "src/spaces/rendering/robogs_worker.py").read_text()
    check("ensure_pycolmap()" in re_src, "render_embodiment repairs before spawning")
    check(re_src.index("ensure_pycolmap()") < re_src.index("subprocess.run(cmd"),
          "...and does so BEFORE the spawn, or it could not help")
    check("ensure_pycolmap()" in rw_src, "robogs_worker repairs before importing")
    check(rw_src.index("ensure_pycolmap()") < rw_src.index("spec.loader.exec_module"),
          "...and does so BEFORE loading 4drender, which imports runner.py")


def main() -> int:
    test_vendored_fork_is_pure_python()
    test_repairs_a_broken_pycolmap()
    test_noop_when_already_working()
    test_child_process_inherits()
    test_wired_into_both_render_paths()
    print(f"\nALL PASSED ({_passed} checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
