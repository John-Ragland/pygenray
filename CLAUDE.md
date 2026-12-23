# PyGenRay

Python package for simulated 2D ray-based acoustic propagation modeling in underwater environments, designed for acoustic tomography applications.

## Environment

Use `uv` for all environment and package management — never `pip` or `python` directly.

```bash
uv sync --group dev   # install with dev dependencies
uv run pytest tests/  # run tests
```

## Testing

```bash
uv run pytest tests/              # full suite
uv run pytest tests/ --cov=pygenray  # with coverage
uv run pytest --regenerate-physics tests/  # regenerate physics regression fixtures
uv run pytest --run-validation tests/     # also run the slow validation tests (~45 s more)
```

## Architecture

Source lives in `src/pygenray/`. Key modules:

- `environment.py` — `OceanEnvironment2D`, sound speed profiles (e.g. `munk_ssp()`)
- `launch_rays.py` — `shoot_rays()` (fan, parallel), `shoot_ray()` (single)
- `ray_objects.py` — `Ray` and `RayFan` data classes with plotting methods
- `eigenrays.py` — `find_eigenrays()` using regula falsi root-finding
- `integration_processes.py` — core ray ODEs (`derivsrd()`), Numba JIT-compiled
- `cli.py` — `pygenray` console script (`pygenray --benchmark`)
- `validation/` — validation suite: scenarios, numba references, ray/arrival matching, accuracy ratios (`pygenray --validate`)
- `benchmark/` — scaling / end-to-end benchmark (`runner.py` measurements, `report.py` tables/JSON/plots, `environments.py` tiers, `gm_field.py` Garrett-Munk field generator)
- `data/gm_field.npz` — packaged GM internal-wave field; regenerate with `uv run python -m pygenray.benchmark.gm_field`

## Benchmarking

```bash
uv run pygenray --benchmark --quick   # ~1 min
uv run pygenray --benchmark           # ~15-20 min, all tiers, 1..N CPUs
```

`benchmark/runner.py::run_fan` mirrors the multiprocessing branch of `shoot_rays()` to timestamp each ray; keep it in sync if that branch changes. Run benchmarks on an otherwise idle machine (the report warns when load average is high).

## Validation

`tests/test_validation.py` checks that numba reproduces the stored references in `tests/fixtures/reference/`, and that every other registered method passes the acceptance rule (see `docs/validation.md`). These tests are marked `validation` and are skipped unless `--run-validation` is passed; run them before merging any change to the numba path or to a registered method.

```bash
uv run pygenray --validate                          # report for numba vs references
uv run pygenray --validate --method NAME            # report for another method
uv run pygenray --validate --regenerate-reference   # only after an intended numba change; commit the new .npz files
```

If a change to the numba path makes the reference test fail and the change was not intended, fix the change; do not regenerate the references.

## Coordinate Convention

There is a sign flip between the user-facing API and internal ODE integration:

- **User-facing:** positive `z` = downward (ocean depth), positive launch angle = toward surface
- **Internal ODE:** negative `z` convention

Respect this distinction when modifying ray integration or `Ray`/`RayFan` attribute handling.

## Performance

`derivsrd()` in `integration_processes.py` is JIT-compiled with Numba (`fastmath=True`). Avoid introducing pure-Python loops in hot paths. `shoot_rays()` uses multiprocessing — be careful with shared state.
