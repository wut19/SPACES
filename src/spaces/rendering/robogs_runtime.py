"""RoboGS runtime repair: make the vendored ``pycolmap`` importable, wherever we run.

``thirdparty/robogs/robogs/vis/utils/colmap.py`` does ``from pycolmap import
SceneManager`` at IMPORT time, so a venv without pycolmap breaks EVERY render at once
-- the resident RoboGS worker exits during startup ("falling back to per-episode
subprocess renders") and then each subprocess dies rc=1 within seconds. It reads like
a render bug and is not one.

The streaming orchestrator already falls back to the vendored fork by putting it on
PYTHONPATH, but that only helps a run launched through that script. A batch4 run
started outside it lost all 62 renders to exactly this, so the repair belongs HERE,
next to the code that needs it, where it applies however the pipeline was started.

Two facts make this safe and cheap:

* the vendored fork (``thirdparty/pycolmap``, the rmbrualla one) is PURE PYTHON for
  ``SceneManager``, so putting it on the path needs no build step;
* the PyPI package named ``pycolmap`` is a DIFFERENT project (C++ bindings) with no
  ``SceneManager`` at all, so pip-installing that is never the fix. The image's
  setuptools 59.6.0 also predates PEP 621 and silently builds the vendored fork as a
  nameless empty ``UNKNOWN-0.0.0`` wheel -- which imports but has no ``SceneManager``,
  hence checking the SYMBOL rather than the module.

Also exports to ``PYTHONPATH`` so child processes (``robogs/4drender.py``) inherit it:
the render path spawns a subprocess, and fixing only our own ``sys.path`` would leave
the child exactly as broken.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_VENDORED = _REPO_ROOT / "thirdparty" / "pycolmap"


def _importable() -> bool:
    """Is ``pycolmap.SceneManager`` -- the symbol robogs needs -- available?"""
    try:
        from pycolmap import SceneManager  # noqa: F401
        return True
    except Exception:
        return False


def ensure_pycolmap(verbose: bool = True) -> bool:
    """Make ``pycolmap.SceneManager`` importable here AND in child processes.

    Returns True if it is available afterwards. Never raises: stages that do not
    touch RoboGS must not be blocked by this, and a render that still cannot import
    it fails loudly per item anyway.
    """
    if _importable():
        return True
    if not _VENDORED.is_dir():
        if verbose:
            print(f"[robogs-runtime] pycolmap missing and no vendored copy at "
                  f"{_VENDORED}; every render will fail", file=sys.stderr, flush=True)
        return False

    v = str(_VENDORED)
    if v not in sys.path:
        sys.path.insert(0, v)
    # Prepend for children too -- 4drender.py runs as a subprocess. Prepended, not
    # appended, so it also beats a broken empty "UNKNOWN" install in site-packages.
    cur = os.environ.get("PYTHONPATH", "")
    if v not in cur.split(os.pathsep):
        os.environ["PYTHONPATH"] = v + (os.pathsep + cur if cur else "")

    # Drop any ALREADY-IMPORTED pycolmap before retrying. Adding a path does nothing
    # if a broken one is cached in sys.modules -- which is exactly the "imports but has
    # no SceneManager" case (the UNKNOWN-0.0.0 wheel), where something imported it
    # successfully before we got here. Without this the repair silently no-ops.
    import importlib
    for name in [n for n in sys.modules if n == "pycolmap" or n.startswith("pycolmap.")]:
        del sys.modules[name]
    importlib.invalidate_caches()

    ok = _importable()
    if verbose:
        if ok:
            import pycolmap
            print(f"[robogs-runtime] pycolmap was missing from this env; using the "
                  f"vendored fork at {pycolmap.__file__}", flush=True)
        else:
            print(f"[robogs-runtime] pycolmap STILL unimportable after adding {v} — "
                  f"every render will fail", file=sys.stderr, flush=True)
    return ok
