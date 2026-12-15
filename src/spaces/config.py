"""
Central YAML-config support for every ``spaces`` command-line entry point.

All ``python -m spaces.<...>`` tools read their argument *defaults* from a single
YAML config file, so a whole run's settings can be captured in one place and
reused. Command-line arguments always win, so the config only ever fills in
values you did not pass explicitly.

Precedence (highest first)::

    1. explicit command-line arguments      (e.g. --device cpu)
    2. the module's section in the config    (e.g. "extrinsic.fit_extrinsic":)
    3. the "common" section in the config    (shared across every module)
    4. the argparse hard-coded default       (the ``default=`` in add_argument)

Config discovery (first existing file wins)::

    1. ``--config PATH`` on the command line
    2. ``$SPACES_CONFIG`` environment variable
    3. ``./spaces.yaml`` in the current working directory
    4. ``<repo>/configs/spaces.yaml`` (the shipped defaults)

YAML layout — top-level keys are either ``common`` or a module id
(``python -m spaces.<module id>``); the inner keys are argparse ``dest`` names,
i.e. the ``--flag`` with dashes turned to underscores::

    common:                 # applied to every module that has the dest
      device: cuda
      source: franka_robotiq
    dataset.droid2cei:
      input_dir: data/droid
      output_dir: data/droid_cei
      fps: 30.0
    pipeline.stream:
      cameras: [ext1, ext2]

Wire it into a CLI by calling :func:`apply_config` on the parser right before
``parser.parse_args()``::

    from spaces.config import apply_config
    ...
    apply_config(parser, "pipeline.stream")
    args = parser.parse_args()

``apply_config`` also:

* adds a ``--config PATH`` flag to the parser (so it shows up in ``--help``),
* relaxes ``required=True`` on any argument the config provides a value for,
* relaxes a ``required`` mutually-exclusive group when the config satisfies one
  of its members,
* expands a leading ``~`` in string values to the user's home directory.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Optional

try:  # PyYAML ships with the SPACES env; degrade gracefully if it is missing.
    import yaml
except Exception:  # pragma: no cover - only hit when PyYAML is unavailable
    yaml = None  # type: ignore[assignment]

# ``src/spaces/config.py`` -> repo root is two parents up from the package dir.
_REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = _REPO_ROOT / "configs" / "spaces.yaml"
ENV_VAR = "SPACES_CONFIG"
COMMON_SECTION = "common"


# --------------------------------------------------------------------------- #
# Discovery / loading
# --------------------------------------------------------------------------- #
def find_config_path(cli_path: Optional[str] = None) -> Optional[Path]:
    """Return the first config file that exists, following the documented
    search order, or ``None`` if none is found."""
    candidates: list[Optional[Path]] = []
    if cli_path:
        candidates.append(Path(cli_path).expanduser())
    env = os.environ.get(ENV_VAR)
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(Path.cwd() / "spaces.yaml")
    candidates.append(DEFAULT_CONFIG_PATH)
    for cand in candidates:
        try:
            if cand is not None and cand.is_file():
                return cand
        except OSError:
            continue
    return None


def load_config(path: Optional[Path]) -> dict:
    """Parse a YAML config file into a dict (empty dict if ``path`` is None)."""
    if path is None:
        return {}
    if yaml is None:
        raise RuntimeError(
            "A spaces config was requested but PyYAML is not installed "
            "(`pip install pyyaml`)."
        )
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"spaces config {path} must be a mapping at the top level.")
    return data


def _expand(value: Any) -> Any:
    """Expand a leading ``~`` in string values (recursing into lists/tuples)."""
    if isinstance(value, str) and value.startswith("~"):
        return os.path.expanduser(value)
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_expand(v) for v in value)
    return value


def parse_camera_overrides(value: Any, cast=float) -> dict:
    """Normalize a per-camera override into ``{camera: cast(value)}``.

    Accepts either a mapping (from YAML, e.g. ``{wrist: 0.5}``) or a list of
    ``"camera=value"`` tokens (from the CLI, e.g. ``["wrist=0.5", "ext1=0.2"]``).
    ``None`` / empty -> ``{}``."""
    if not value:
        return {}
    if isinstance(value, dict):
        return {str(k): cast(v) for k, v in value.items()}
    out: dict = {}
    for tok in value:
        s = str(tok)
        if "=" not in s:
            raise ValueError(f"expected 'camera=value', got {tok!r}")
        cam, v = s.split("=", 1)
        out[cam.strip()] = cast(v.strip())
    return out


def section_for(config: dict, module: str) -> dict:
    """Merge the ``common`` section with the module's own section (module wins)
    and expand ``~`` in the resulting values."""
    merged: dict[str, Any] = {}
    common = config.get(COMMON_SECTION)
    if isinstance(common, dict):
        merged.update(common)
    sec = config.get(module)
    if isinstance(sec, dict):
        merged.update(sec)
    elif sec is not None:
        raise ValueError(
            f"spaces config section '{module}' must be a mapping, got {type(sec).__name__}."
        )
    return {k: _expand(v) for k, v in merged.items()}


# --------------------------------------------------------------------------- #
# argparse integration
# --------------------------------------------------------------------------- #
def _pre_parse_config_path(argv: Optional[list[str]]) -> Optional[str]:
    """Sniff ``--config`` out of argv without disturbing the real parser."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config", default=None)
    try:
        ns, _ = pre.parse_known_args(argv)
    except SystemExit:
        # ``--config`` used without a value etc. — let the real parser report it.
        return None
    return ns.config


def apply_config(
    parser: argparse.ArgumentParser,
    module: str,
    argv: Optional[list[str]] = None,
    *,
    verbose: Optional[bool] = None,
) -> argparse.ArgumentParser:
    """Apply the YAML config's values for ``module`` as defaults on ``parser``.

    Call this immediately before ``parser.parse_args()``. Explicit command-line
    arguments still override the config because config values are installed via
    ``parser.set_defaults`` (argparse only overrides a default when the flag is
    actually seen on the command line).

    Parameters
    ----------
    parser : the module's fully-built ``ArgumentParser``.
    module : the config section id, e.g. ``"pipeline.stream"``.
    argv   : argument list to sniff ``--config`` from (defaults to ``sys.argv``).
    verbose: print a one-line note to stderr when keys are applied. Defaults to
             the truthiness of ``$SPACES_CONFIG_DEBUG``.
    """
    if verbose is None:
        verbose = bool(os.environ.get("SPACES_CONFIG_DEBUG"))

    # Make --config discoverable in --help and explicitly passable.
    dests = {a.dest for a in parser._actions}
    if "config" not in dests:
        parser.add_argument(
            "--config", default=None, metavar="PATH",
            help="Path to a spaces YAML config (see configs/spaces.yaml). Command-line "
                 "args override config values. Search order: --config, $SPACES_CONFIG, "
                 "./spaces.yaml, configs/spaces.yaml.",
        )

    cli_path = _pre_parse_config_path(argv)
    path = find_config_path(cli_path)
    try:
        config = load_config(path)
    except Exception as exc:  # surface a clear error rather than a stack trace
        parser.error(f"failed to load spaces config {path}: {exc}")
        return parser  # unreachable (parser.error exits) but keeps type-checkers happy

    section = section_for(config, module)
    if not section:
        return parser

    action_by_dest = {a.dest: a for a in parser._actions}
    applied: dict[str, Any] = {}
    for key, value in section.items():
        action = action_by_dest.get(key)
        if action is None:
            # Key belongs to another module (or is a typo) — ignore for this parser.
            continue
        applied[key] = value
        # Let the config satisfy an otherwise-required argument.
        if getattr(action, "required", False):
            action.required = False

    # Relax a required mutually-exclusive group if the config satisfies a member.
    for group in getattr(parser, "_mutually_exclusive_groups", []):
        if getattr(group, "required", False) and any(
            a.dest in applied for a in group._group_actions
        ):
            group.required = False

    if applied:
        parser.set_defaults(**applied)
        if verbose:
            print(
                f"[spaces.config] {module}: applied {len(applied)} key(s) "
                f"from {path}",
                file=sys.stderr,
            )
    return parser
