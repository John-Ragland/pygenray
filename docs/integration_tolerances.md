# Integration Tolerances

The ray equations are integrated with {func}`scipy.integrate.solve_ivp` (RK45). Its step-size
control takes a relative tolerance `rtol` and an absolute tolerance `atol`, and both are
arguments of {func}`pygenray.shoot_ray`, {func}`pygenray.shoot_rays` and (through its
keyword arguments) {func}`pygenray.find_eigenrays`. This page explains why `atol` has to be set
**per ray variable**, quantifies the accuracy/cost trade-off at 150 km, and sets out the options
for the default. The default itself is unchanged (see [Default](#default)).

```{admonition} Summary
:class: tip

- With a single scalar `atol = 1e-6` (scipy's default, and pygenray's behaviour until now), the
  ray parameter p = sin θ / c, which is about 1e-4 s/m, is effectively **not error-controlled**. Tightening
  `rtol` cannot fix this. Below `rtol ≈ 1e-9` neither accuracy nor cost changes.
- At 150 km through an internal-wave field, this leaves **metres** of end-depth error, and the
  error **jitters** from ray to ray (1–5 m rms between rays 0.25 millidegrees apart). That jitter
  is what sets how tightly {func}`~pygenray.find_eigenrays` can converge (`ztol`).
- The default is still scipy's `atol = 1e-6` for every variable, so default results are unchanged.
  Pass `atol` per variable to do better. Scaling it to each variable's size,
  **`atol = rtol × [100 s, 1000 m, 1e-4 s/m]`**, makes `rtol` the single accuracy setting again.
  At `rtol = 1e-9`
  (`atol = [1e-7 s, 1e-6 m, 1e-13 s/m]`) the end-depth error and the jitter fall about **10–20×**,
  at **3–6×** the integration cost.
- Travel time measured *along the timefront* (at a fixed receiver depth) is already accurate to
  ≲ 1 µs with today's settings for refracted rays. It is the end depth, and therefore the eigenray
  search, that the tolerances mostly affect.
```

## Why a scalar `atol` fails

`solve_ivp` accepts a step when, for every component *i* of the state `y = [t, z, p]`, the
estimated local error satisfies roughly

```{math}
|e_i| \lesssim \mathrm{atol}_i + \mathrm{rtol}\,|y_i| .
```

The three ray variables differ in size by seven orders of magnitude:

| variable | typical size | `atol + rtol·|y|` with `atol = 1e-6`, `rtol = 1e-9` | relative tolerance this implies |
|---|---|---|---|
| travel time t | 100 s | 1.0e-6 s | 1e-8 |
| depth z | 1000 m | 1.0e-6 m | 1e-9 |
| ray parameter p = sin θ / c | 1e-4 s/m | **1.0e-6 s/m** | **1e-2** |

For p, `atol` dominates `rtol·|p| ≈ 1e-13` by seven orders of magnitude. The step-size control
would accept a per-step error in p of up to 1 %, equivalent to about 0.1° of ray angle. In
practice the depth tolerance limits the steps indirectly. But the error in p, and through
dz/dx = c p / √(1 − c²p²) the error in depth, is not controlled by `rtol` at all. That is why
lowering `rtol` from 1e-9 to 1e-12 changes neither the error nor the number of steps (series
"today" in Figure 1 stalls). Because adaptive step sequences change discontinuously with the
launch angle, the left-over error is not a smooth bias. It **jitters** from ray to ray (Figure 2).

Setting `atol` per variable removes the problem. `atol` accepts a scalar or a length-3 sequence
ordered `[travel time (s), depth (m), ray parameter (s/m)]`:

```python
ray = pr.shoot_ray(source_depth, 0, 10.0, 150e3, 1000, env,
                   rtol=1e-9, atol=(1e-7, 1e-6, 1e-13))
```

## Study

Script: `docs/integration_tolerances/run_study.py`; figures and tables:
`docs/integration_tolerances/make_figures.py`; raw per-ray results:
`docs/integration_tolerances/results/rays.csv.gz`.

**Geometry.** 150 km range, source at 1000 m, flat-earth transform on (the default). Eight fans
centred on ±4°, ±8°, ±12°, ±16°, each of 9 rays spanning ±1 millidegree. That is 72 rays per
setting and environment. The ±16° fans interact with the bottom.

**Environments.**

| name | sound speed | bathymetry |
|---|---|---|
| `munk` | range-independent Munk profile (Δz = 5 m) | flat, 4800 m |
| `gm` | Munk + Garrett–Munk internal waves (same GM81 parameters and seed as the benchmark's `gm` tier, generated out to 150 km; 1501 × 1001 grid, Δr = 100 m, Δz = 5 m) | flat, 4800 m |
| `gm_bathy` | as `gm` | 25 m grid, shoaling 4800 → 4300 m plus four sinusoids of 3–29 km wavelength (≤ 40 m amplitude) |

**Reference.** Every ray is also traced with DOP853 (an independent 8th-order method) at
`rtol = 1e-13`, `atol = [1e-12 s, 1e-12 m, 1e-19 s/m]`. A second, looser reference (DOP853,
`rtol = 1e-12`) gives the floor to which the reference itself is converged: the dashed line in
Figure 1.

**Settings compared.** Five families, 27 settings in total:

- **A**: today's scalar `atol = 1e-6`, `rtol` from 1e-6 to 1e-12;
- **B**: `rtol = 1e-9`, only `atol_p` tightened, from 1e-8 to 1e-15;
- **C**: `atol = rtol × [100 s, 1000 m, 1e-4 s/m]` (absolute tolerance matched to each
  variable's size), `rtol` from 1e-6 to 1e-12;
- **D, E**: `rtol = 1e-9`, `atol_p = 1e-13`, with `atol_t` or `atol_z` varied, to check whether
  they matter.

**Metrics** (all at the receiver range):

- *end-depth error*: |z_end − z_ref|. Eigenray convergence depends on this.
- *time error along the timefront*: the travel-time error after sliding the ray's end point to
  the reference end depth along the timefront, t_err − p·z_err. This is the error in the arrival
  time at a fixed receiver depth, i.e. what an eigenray time carries once the end-point miss
  is corrected for.
- *depth jitter*: rms within each 9-ray fan of the end-depth error after removing a linear
  trend in launch angle. This is the ray-to-ray noise a root-finder sees.
- *cost*: right-hand-side evaluations per ray (`nfev`), which is independent of machine load.
  On the machine used, one evaluation cost 4.5–5 µs (serial). Today's settings therefore
  take ≈ 6 ms per ray in `munk` and ≈ 29 ms per ray in `gm`.

Statistics are the 95th percentile over rays. One fan (`gm_bathy`, +16°) is
**ill-conditioned**: the two references disagree there by 3 m, and the reference end depth
jumps by 2 km between neighbouring rays 0.25 millidegrees apart. It is excluded from the
statistics (63 rays remain for `gm_bathy`) and discussed below.

The study ran on 2026-12-04 at commit `6c0e02b` plus this branch's `atol` change. The machine was heavily
loaded at the time, which is one reason cost is reported as `nfev`.

## Results

![Accuracy vs cost](integration_tolerances/frontier.png)

*Figure 1. End-depth error (top) and travel-time error along the timefront (bottom) against the
cost per ray, for three families of settings. Circled: today's default and the proposed default.
Dashed: agreement of the two reference solutions (the floor of what can be measured).*

| settings | cost (Munk / GM / GM+bathy) | end-depth error, m (Munk / GM / GM+bathy) | time error along timefront, µs (Munk / GM / GM+bathy) | depth jitter within a fan, m rms (GM / GM+bathy) |
|---|---|---|---|---|
| **today**: rtol 1e-9, atol 1e-6 (all) | 1.0× / 1.0× / 1.0× | 0.074 / 3.7 / 16 | 0.32 / 0.52 / 15 | 1.3 / 4.9 |
| rtol 1e-12, atol 1e-6 (all) | 1.2× / 1.2× / 1.2× | 0.12 / 3 / 16 | 0.22 / 0.42 / 20 | 1.1 / 5.5 |
| rtol 1e-9, atol (1e-6, 1e-6, 1e-12) | 1.2× / 2.7× / 2.7× | 0.043 / 0.45 / 2.3 | 0.23 / 0.17 / 0.3 | 0.16 / 1.1 |
| rtol 1e-9, atol (1e-6, 1e-6, 1e-13) | 3.3× / 6.1× / 6.1× | 0.018 / 0.2 / 0.45 | 0.16 / 0.064 / 0.14 | 0.071 / 0.27 |
| scaled, rtol 1e-8 | 0.9× / 2.4× / 2.4× | 0.04 / 0.94 / 12 | 0.37 / 0.22 / 12 | 0.37 / 1.9 |
| **proposed** (not default): scaled, rtol 1e-9 | 3.2× / 6.0× / 6.0× | 0.02 / 0.27 / 0.88 | 0.15 / 0.08 / 0.12 | 0.073 / 0.4 |
| scaled, rtol 1e-10 | 11.7× / 12.9× / 12.9× | 0.0063 / 0.062 / 0.46 | 0.047 / 0.022 / 0.054 | 0.02 / 0.11 |
| scaled, rtol 1e-11 | 32.8× / 22.3× / 22.3× | 0.0015 / 0.0043 / 0.079 | 0.015 / 0.0063 / 0.019 | 0.0026 / 0.033 |
| check reference (DOP853, rtol 1e-12) | 294× / 108× / 108× | 0.00026 / 0.0019 / 0.014 | 0.004 / 0.0024 / 0.0033 | 0.00084 / 0.0054 |

"Scaled" means `atol = rtol × [100 s, 1000 m, 1e-4 s/m]`. Cost is relative to today's settings in
the same environment. The full per-setting table is in `docs/integration_tolerances/tables.md`.

What the study shows:

1. **`rtol` alone has stopped working at today's settings.** With scalar `atol = 1e-6`, going
   from `rtol = 1e-9` to `1e-12` costs 20 % more and changes nothing (GM: 3.7 → 3.0 m).
2. **The ray-parameter tolerance is the one that matters.** Tightening `atol_p` alone gives
   almost all of the improvement (family B). `atol_t` has no measurable effect: 1e-3 to 1e-12
   gives the same cost and error. Travel time does not feed back into the dynamics. `atol_z`
   matters only when loosened to 1e-3 m (2× worse). Tightening it below 1e-6 m changes nothing.
3. **Families B and C lie on the same accuracy/cost curve**, so there is no free lunch, only a
   choice of operating point. C has the advantage that `rtol` controls accuracy all the way
   down, to millimetres at `rtol = 1e-11` (22× cost).
4. **In a flat or range-independent ocean (`munk`), the default is already fine**: 7 cm and
   0.3 µs. The problem appears with range-dependent sound speed and grows with bottom
   interaction.
5. **Travel time along the timefront is robust.** With today's settings, refracted rays in `gm` have
   0.5 µs error along the timefront despite 3.7 m end-depth error. The error moves the ray *along*
   the timefront, not off it. For multiply bottom-bouncing rays (`gm_bathy`) the timefront error
   at today's settings is 15 µs, and 0.1 µs at the proposed settings.

![Ray-to-ray jitter of the end-depth error](integration_tolerances/fan_errors.png)

*Figure 2. End-depth error against launch angle within single 2-millidegree fans. With today's
settings (blue) the error flips sign between neighbouring rays. It is noise, not a bias, and
grows with bottom interaction (left to right: 1 m, 5 m, 28 m). With per-variable `atol`
(orange, green) it shrinks 10–20×.*

### Ill-conditioned arrivals

Per fan, the reference end depth varies across 2 millidegrees by:

| fan | bounces (bottom / surface) | spread of reference end depth | largest jump between neighbouring rays | today: max error | proposed: max error | check reference: max error |
|---|---|---|---|---|---|---|
| `gm`, −12° | 0 / 0 | 5 m | 0.6 m | 1.1 m | 0.08 m | 0.0003 m |
| `gm`, −16° | 4 / 3 | 34 m | 5.4 m | 5.2 m | 0.37 m | 0.005 m |
| `gm_bathy`, −16° | 5 / 4 | 284 m | 63 m | 28 m | 1.7 m | 0.035 m |
| `gm_bathy`, +16° | 5 / 6 | **2330 m** | **2090 m** | 2660 m | 630 m | **3.1 m** |

The true sensitivity dz_end/dθ grows quickly with bottom interaction. For the `gm_bathy` +16° fan
the end depth jumps by 2 km between rays 0.25 millidegrees apart, and even the two references
(DOP853 at `rtol` 1e-12 and 1e-13) disagree by metres. No tolerance makes this arrival
well determined. An eigenray search will land somewhere in it, and its end-point miss can't be
trusted to lie on one smooth timefront. Such arrivals should be identified and down-weighted or
dropped downstream rather than tightened. This study does not establish whether the
sensitivity is physical (bounces off a curved bottom defocus like a convex mirror) or partly
an artefact of reflecting with a cubic-interpolated slope off a piecewise-linear bottom.

## Consequences for eigenrays

{func}`~pygenray.find_eigenrays` uses regula falsi on the launch angle and stops when the end
depth is within `ztol` of the receiver. No root-finder can converge below the ray-to-ray jitter
of the end depth, so the jitter sets the smallest usable `ztol`:

| settings | `gm` (refracted + 4 bounces) jitter | `gm_bathy` (≤ 5 bounces) jitter | usable `ztol` |
|---|---|---|---|
| today | 1.3 m rms, up to 5 m | 4.9 m rms, up to 28 m | ~10 m |
| proposed (`rtol` 1e-9, scaled `atol`) | 0.07 m rms | 0.4 m rms | ~1 m |
| scaled, `rtol` 1e-11 | 0.003 m rms | 0.03 m rms | ~0.1 m |

Each eigenray costs one ray trace per regula-falsi iteration, so the per-ray cost ratios above
carry over to {func}`~pygenray.find_eigenrays` roughly unchanged.

For arrival times, correcting each eigenray's end point onto the receiver depth along the
timefront (t + p·(z_rx − z_end)) makes the remaining miss irrelevant to first order: the bottom
row of Figure 1 is the error that remains after such a correction. The two measures complement
each other. Tighter tolerances make the eigenray search converge tightly and keep bottom-bouncing
arrivals on their timefront. The correction removes what is left of the miss.

## Default

The default is **`atol = 1e-6` for all three variables**, scipy's own default
(`pygenray.launch_rays.DEFAULT_ATOL`). This is what pygenray did before `atol` could be set, so
integrations with default arguments are unchanged bit-for-bit. Choosing a better default is left
open. The settings marked "proposed" in this page are the leading candidate, not the current
default.

**Leading candidate:** `atol = rtol × [100 s, 1000 m, 1e-4 s/m]`, which at the default
`rtol = 1e-9` is `atol = [1e-7 s, 1e-6 m, 1e-13 s/m]`.

- It restores `rtol` as the one accuracy setting users need to touch. Family C keeps improving
  as `rtol` is tightened, whereas today it stalls at 1e-9.
- It costs 3× (range-independent) to 6× (internal waves) more integration per ray than today.
  In exchange, end-depth error and ray-to-ray jitter fall 10–20×, and timefront error for
  bottom-bouncing rays falls ~100×.
- If cost matters more, `atol = [1e-6, 1e-6, 1e-12]` at `rtol = 1e-9` (2.7× cost, ~8× less
  error) is a reasonable intermediate. If accuracy matters more, `rtol = 1e-10` with scaled
  `atol` gives another 4× for 2× more cost.

## Reproducing

```bash
uv run python docs/integration_tolerances/run_study.py --workers 16   # ~2 min on 16 cores
uv run python docs/integration_tolerances/make_figures.py
```

`run_study.py --quick` runs a 2-fan smoke test. The 150 km GM field is generated on first use and
cached (not committed) in `docs/integration_tolerances/results/`.
