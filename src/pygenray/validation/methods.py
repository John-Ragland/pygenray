"""
Methods under validation, and the registry the validation suite runs them from.

A method is a function ``run(scenario) -> MethodResult``. Two numba methods are built in:

- ``numba``: :func:`pygenray.arrivals.get_arrivals` with its default settings. This is the
  reference every other method is compared against.
- ``numba-tight``: the same code with much tighter integration tolerances and a 100x
  smaller ``ztol``. Its distance from ``numba`` is numba's own numerical error, which
  sets the scale for judging any other method (see :mod:`pygenray.validation.compare`).

Other methods (for example a JAX backend) register themselves with
:func:`register_method`.
"""

from __future__ import annotations

import time
from typing import Callable

import numpy as np

import pygenray as pr

from .results import ArrivalSet, FanEndpoints, MethodResult
from .scenarios import Scenario

#: Settings for the ``numba-tight`` truth proxy, relative to the defaults.
TIGHT_RTOL = 1e-11
TIGHT_ATOL = (1e-9, 1e-8, 1e-13)  # [time (s), depth (m), ray parameter (s/m)]
TIGHT_ZTOL_FACTOR = 0.01
TIGHT_MAX_ITER = 60

_METHODS: dict[str, Callable[[Scenario], MethodResult]] = {}


def register_method(name: str, run: Callable[[Scenario], MethodResult]):
    """Register ``run(scenario) -> MethodResult`` under ``name``."""
    _METHODS[name] = run


def get_method(name: str) -> Callable[[Scenario], MethodResult]:
    if name not in _METHODS:
        raise ValueError(f"unknown method {name!r}; registered: {list(_METHODS)}")
    return _METHODS[name]


def available_methods() -> list[str]:
    return list(_METHODS)


def fan_from_rayfan(thetas, rayfan) -> FanEndpoints:
    """End points of a :class:`pygenray.ray_objects.RayFan` laid out on the scenario fan ``thetas``
    (rays the RayFan dropped are marked not ok)."""
    thetas = np.asarray(thetas, dtype=float)
    n = thetas.size
    out = FanEndpoints(
        thetas=thetas,
        ok=np.zeros(n, bool),
        ts=np.full(n, np.nan),
        zs=np.full(n, np.nan),
        ps=np.full(n, np.nan),
        n_botts=np.full(n, -1),
        n_surfs=np.full(n, -1),
    )
    idx = {float(a): i for i, a in enumerate(thetas)}
    for k, a in enumerate(np.asarray(rayfan.thetas, dtype=float)):
        i = idx[float(a)]
        out.ok[i] = True
        out.ts[i] = rayfan.ts[k, -1]
        out.zs[i] = rayfan.zs[k, -1]
        out.ps[i] = rayfan.ps[k, -1]
        out.n_botts[i] = rayfan.n_botts[k]
        out.n_surfs[i] = rayfan.n_surfs[k]
    return out


def arrivals_from_pr(arrivals, receiver_depths) -> ArrivalSet:
    """Flatten a :class:`pygenray.ray_objects.Arrivals` (dicts keyed by receiver depth index)."""
    rd = np.asarray(receiver_depths, dtype=float)
    keys = range(len(rd))

    def cat(attr, dtype=float):
        parts = [
            np.asarray(getattr(arrivals, attr).get(i, []), dtype=dtype).ravel()
            for i in keys
        ]
        return np.concatenate(parts) if parts else np.zeros(0, dtype)

    def per_depth(attr):
        d = getattr(arrivals, attr)
        # num_eigenrays is keyed by depth value, num_eigenrays_found by index
        return np.array(
            [d.get(i, d.get(rd[i], d.get(float(rd[i]), 0))) for i in keys], int
        )

    counts = [len(np.atleast_1d(arrivals.ts.get(i, []))) for i in keys]
    return ArrivalSet(
        receiver_depths=rd,
        num_brackets=per_depth("num_eigenrays"),
        num_found=per_depth("num_eigenrays_found"),
        depth_idx=np.repeat(np.arange(len(rd)), counts),
        launch_angles=cat("launch_angles"),
        ts=cat("ts"),
        t_raw=cat("t_raw"),
        z_raw=cat("z_raw"),
        ps=cat("ps"),
        received_angles=cat("received_angles"),
        n_botts=cat("n_botts", int),
        n_surfs=cat("n_surfs", int),
    )


def run_numba(
    scenario: Scenario,
    *,
    rtol=1e-9,
    atol=None,
    ztol=None,
    max_iter=20,
    n_processes=None,
    method_name="numba",
) -> MethodResult:
    """Run :func:`pygenray.arrivals.get_arrivals` on ``scenario`` and reduce its output."""
    env = scenario.build_environment()
    ztol = scenario.ztol if ztol is None else ztol
    t0 = time.perf_counter()
    arr = pr.get_arrivals(
        scenario.source_depth,
        scenario.receiver_depths,
        scenario.source_range,
        scenario.launch_angles,
        scenario.receiver_range,
        2,  # only end points are compared
        env,
        rtol=rtol,
        atol=atol,
        ztol=ztol,
        max_iter=max_iter,
        n_processes=n_processes,
        debug=False,
        lightweight=False,
    )
    elapsed = time.perf_counter() - t0
    settings = {"rtol": rtol, "atol": atol, "ztol": ztol, "max_iter": max_iter}
    return MethodResult(
        method_name,
        scenario.name,
        fan_from_rayfan(scenario.launch_angles, arr.rayfan),
        arrivals_from_pr(arr, scenario.receiver_depths),
        settings,
        elapsed,
    )


def run_numba_tight(scenario: Scenario, **kwargs) -> MethodResult:
    return run_numba(
        scenario,
        rtol=TIGHT_RTOL,
        atol=TIGHT_ATOL,
        ztol=scenario.ztol * TIGHT_ZTOL_FACTOR,
        max_iter=TIGHT_MAX_ITER,
        method_name="numba-tight",
        **kwargs,
    )


register_method("numba", run_numba)
register_method("numba-tight", run_numba_tight)
