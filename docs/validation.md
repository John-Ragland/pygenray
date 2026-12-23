# Validation

`pygenray --validate` measures how much a method's results differ from the numba
path, which is the reference implementation. It exists so that a new method, such as a
JAX/GPU backend, a different ODE solver or a change of root finder, can be judged with
numbers rather than by eye.

```bash
uv run pygenray --validate                      # validate numba against its stored references
uv run pygenray --validate --method NAME        # validate another registered method
uv run pygenray --validate --scenarios munk,gm  # a subset of scenarios
uv run pygenray --validate --regenerate-reference   # after an intended change to numba
```

Each run writes `report.md` and `results.json` to `./pygenray-validation-<timestamp>`
(or `--out DIR`).

## What is compared

Every method is run on the same fixed **scenarios**
({py:mod}`pygenray.validation.scenarios`). Each is a full `get_arrivals` problem:

| scenario | environment | what it exercises |
|---|---|---|
| `const` | constant 1500 m/s, flat bottom | reflections only |
| `munk` | range-independent Munk | smooth refraction, turning points |
| `gm` | Munk + Garrett–Munk internal waves, 1001×1001 grid | a rough, piecewise-bilinear field |
| `slope` | Munk, bottom sloping 4800 → 3000 m | the bottom-angle reflection rule |
| `backward` | Munk, shot from 100 km back to 0 km | the mirrored environment |
| `steep` | Munk, ±40° fan | many bounces |

From each run two things are kept ({py:mod}`pygenray.validation.results`):

- the **ray fan end points**: time, depth, ray parameter and bounce counts of every
  launch angle at the receiver range;
- the **arrivals**: launch angle, corrected arrival time, ray parameter, received angle
  and bounce counts of every eigenray.

## How results are matched

- **Fans** are compared at identical launch angles. A ray whose bounce counts differ
  between two methods took a different path, for example a bottom-grazing ray that
  bounces in one and not the other. Such rays are counted as *bounce mismatches* and
  left out of the difference statistics, which would otherwise be dominated by them.
- **Arrivals** are paired within each receiver depth. A pair must have the same bounce
  counts and launch angles within two fan steps, and matching is one-to-one, closest
  first. Unpaired reference arrivals are *missing*, unpaired candidate arrivals are
  *extra*.

Differences are summarised as median / p99 / max of the absolute difference.

## Judging a difference: numba's own error

A raw difference such as "4e-5 s" means little on its own: numba is not exact either.
In the `gm` scenario, numba at its default tolerances differs from numba at tighter
tolerances by about 0.4 ms (p99) at the receiver, because the bilinear sound speed field
has kinks at every grid line.

So each scenario has two stored references, both produced by numba:

- `numba`: {py:func}`pygenray.arrivals.get_arrivals` with its default settings;
- `numba-tight`: the same code with `rtol = 1e-11`, a per-variable
  `atol = (1e-9 s, 1e-8 m, 1e-13 s/m)` and a 100× smaller `ztol`. This stands in
  for the true answer.

numba's **error** is its distance from `numba-tight`. A candidate's error is measured
the same way, and the **accuracy ratio** is

```{math}
\text{ratio} = \frac{p_{99} \, \lvert \text{candidate} - \text{numba-tight} \rvert}{p_{99} \, \lvert \text{numba} - \text{numba-tight} \rvert}
```

A ratio of 1 means the candidate is as accurate as numba, and below 1 means more
accurate. The direct difference from numba is reported too, but it mixes the errors of
both methods, so it is not used for the ratio.

## Pass rule

{py:class}`pygenray.validation.compare.Acceptance`, with these defaults:

- the accuracy ratio is at most 3 for fan travel time, fan depth and arrival time;
- against `numba-tight`, the candidate has at most max(2, 5% of the total) more
  missing arrivals, fan bounce mismatches and dropped fan rays than numba has.

Extra arrivals never fail: a method may find eigenrays that numba misses.

## The tests

The unit tests of the comparison code in `tests/test_validation.py` run with the rest
of the suite. The two gates below take about 45 s, so they are marked `validation` and
skipped unless asked for:

```bash
uv run pytest --run-validation tests/
```

Run them before merging any change to the numba path or to a registered method.

- **Reference test.** Today's numba must reproduce the stored references, with bounce
  counts and eigenray counts exactly and values to within 0.1% of numba's own error.
  On the machine that generated them the difference is exactly zero, and even a 1%
  change of `rtol` fails it. If numba was changed on purpose, regenerate the
  references and commit them with the change.
- **Other methods.** Every method registered with
  {py:func}`pygenray.validation.methods.register_method`, other than the two numba ones, must
  pass the acceptance rule on every scenario.

References live in `tests/fixtures/reference/` (one `.npz` per scenario, about
400 kB in total). They record the git commit, library versions and host they were made
with.

## Adding a method

A method is a function `run(scenario) -> MethodResult`. Build the
{py:class}`~pygenray.validation.results.FanEndpoints` and
{py:class}`~pygenray.validation.results.ArrivalSet` from your own output (same sign
conventions as `pr.RayFan` and `pr.Arrivals`), then call
`pygenray.validation.register_method("my-method", run)` where the method's module is
imported. {py:func}`pygenray.validation.methods.run_numba` is the worked example.
