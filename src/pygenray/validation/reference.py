"""
Stored numba references, and running a method against them.

The reference for a scenario is one ``.npz`` file holding the ``numba`` and
``numba-tight`` results plus metadata (pygenray version, git commit, library versions,
host, date). References are regenerated only on purpose, after an intended change to
the numba path, with ``pygenray --validate --regenerate-reference``.
"""

from __future__ import annotations

import datetime
import pathlib
import platform
import subprocess

from .compare import Assessment, assess
from .methods import get_method
from .results import load_results, save_results
from .scenarios import Scenario, get_scenarios

#: default location, relative to the repository root
DEFAULT_REFERENCE_DIR = pathlib.Path("tests") / "fixtures" / "reference"


def reference_path(
    scenario: Scenario, reference_dir=DEFAULT_REFERENCE_DIR
) -> pathlib.Path:
    return pathlib.Path(reference_dir) / f"{scenario.name}.npz"


def _git_commit():
    here = pathlib.Path(__file__).resolve().parent
    try:
        out = subprocess.run(
            ["git", "describe", "--always", "--dirty", "--long"],
            cwd=here,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def environment_metadata() -> dict:
    from importlib.metadata import PackageNotFoundError, version

    import numba
    import numpy
    import scipy

    try:
        pygenray_version = version("pygenray")
    except PackageNotFoundError:
        pygenray_version = None

    return {
        "pygenray": pygenray_version,
        "git": _git_commit(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "date": datetime.datetime.now().isoformat(timespec="seconds"),
    }


def generate_reference(
    scenario: Scenario, reference_dir=DEFAULT_REFERENCE_DIR, log=print
):
    """Run ``numba`` and ``numba-tight`` on ``scenario`` and save them."""
    results = {}
    for name in ("numba", "numba-tight"):
        log(f"  {scenario.name}: running {name}")
        results[name] = get_method(name)(scenario)
    path = reference_path(scenario, reference_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_results(path, results, environment_metadata())
    return path


def load_reference(scenario: Scenario, reference_dir=DEFAULT_REFERENCE_DIR):
    """``(numba, numba_tight, metadata)`` for ``scenario``."""
    path = reference_path(scenario, reference_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"no reference for scenario {scenario.name!r} at {path}; generate it with "
            "`pygenray --validate --regenerate-reference`"
        )
    results, metadata = load_results(path)
    return results["numba"], results["numba-tight"], metadata


def validate(
    method: str, scenarios=None, reference_dir=DEFAULT_REFERENCE_DIR, log=print
) -> list[Assessment]:
    """Run ``method`` on each scenario and assess it against the stored references."""
    run = get_method(method)
    out = []
    for scenario in get_scenarios(scenarios):
        numba, tight, _ = load_reference(scenario, reference_dir)
        log(f"  {scenario.name}: running {method}")
        cand = run(scenario)
        out.append(assess(numba, tight, cand, max_dtheta=2 * scenario.fan_spacing))
    return out
