# PygenRay
rhymes with "eigen-ray"

Modern python based ray code for modelling underwater acoustic propagation, built on top of existing numerical integration methods in scipy :mod:`scipy.integrate`. This allows for more specific control over the numerical integration methods used for solving the ray equations.

```{warning}
Some of the main functionality of this package is still under development. If you run into any errors, please feel free to submit an issue. I may or may not be able to get to it, so you might also have to play around with trying to fix it yourself.


```{toctree}
:maxdepth: 2
:hidden:

api
benchmark
validation

```

## Quick Start

### Installation
```bash
pip install pygenray
```

### Run a simple ray code

Set up the environment, model parameters and shoot a ray fan.
```python
import pygenray as pr
import numpy as np
import matplotlib.pyplot as plt

source_depth = 1000
source_range = 0
launch_angles = np.linspace(-20, 20, 1000)  # launch angles in degrees
receiver_range = 100e3  # receiver range in meters
num_range_save = 10000  # number of range points to save
environment = pr.OceanEnvironment2D()
receiver_depths=[1000]

rays = pr.shoot_rays(
    source_depth,
    source_range,
    launch_angles,
    receiver_range,
    num_range_save,
    environment,
)
```

Solve for eigen rays
```python
eigenrays = pr.find_eigenrays(
    rays,
    receiver_depths,
    source_depth,
    source_range,
    receiver_range,
    num_range_save,
    environment
)
```

Plot time-front, arrival times and angles, and eigenray paths.
```python
fig = plt.figure(figsize=(13,3))

plt.subplot(1,3,1)
rays.plot_time_front()

plt.subplot(1,3,2)
environment.plot(cmap='plasma')
eigenrays.plot(c='w')

plt.ylim([5000,0])
plt.subplot(1,3,3)
eigenrays.plot_angle_time()

plt.tight_layout()
```

![img](../imgs/getting_started1.png)

## Physics and Numerical Methods

This section describes what pygenray solves and how. The equations are the same ones documented in {py:mod}`pygenray.integration_processes`; the numerical methods are those in {py:mod}`pygenray.launch_rays`, {py:mod}`pygenray.eigenrays` and {py:mod}`pygenray.arrivals`.

### Coordinates and sign conventions

- Environment depths and source / receiver depths are positive, measured down from the sea surface in meters. Range is measured in meters along the propagation path.
- Launch angles passed to {py:func}`~pygenray.launch_rays.shoot_rays`, {py:func}`~pygenray.launch_rays.shoot_ray` and {py:func}`~pygenray.arrivals.get_arrivals` are positive **toward the surface**.
- Internally the ray equations are integrated in depth (positive down), with the ray angle positive **downward**, so launch angles are negated before integration.
- Ray objects ({py:class}`~pygenray.ray_objects.Ray`, {py:class}`~pygenray.ray_objects.RayFan`, {py:class}`~pygenray.ray_objects.EigenRays`, {py:class}`~pygenray.ray_objects.Arrivals`) store depth `z` and ray parameter `p` with the opposite sign (negative down), so that a positive `p` means a ray heading toward the surface, matching the launch angle convention.

### Ray equations

The ray equations are derived from the Hamiltonian formulation for ray theory [Colosi2016]. The ray state is

```{math}
y = \left [ T, z, p_z \right ]^T
```

where {math}`T` is the travel time, {math}`z` is the depth, and {math}`p_z` is the ray parameter {math}`(\frac{\sin(\theta)}{c})`, with {math}`\theta` the ray angle from horizontal and {math}`c(x, z)` the sound speed. Range, {math}`x`, is the independent variable:

```{math}
:label: eq-ray-t
\frac{dT}{dx} = \frac{1}{c\sqrt{1-c^2 \ p_z^2}}
```

```{math}
:label: eq-ray-z
\frac{dz}{dx} = \frac{c \ p_z}{ \sqrt{1-c^2 \ p_z^2}}
```

```{math}
:label: eq-ray-p
\frac{dp_z}{dx} = -\frac{1}{c^2}\frac{1}{\sqrt{1-c^2 \ p_z^2}}\frac{\partial c}{\partial z}
```

Since {math}`c \, p_z = \sin\theta`, the factor {math}`1/\sqrt{1 - c^2 p_z^2}` is {math}`1/\cos\theta`. It diverges for a vertical ray, which is why rays that turn vertical are terminated (see below). Because range is the independent variable, a ray must always move forward in range: rays that would be reflected backwards are terminated.

These equations are implemented in {py:func}`~pygenray.integration_processes.derivsrd`, compiled with [Numba](https://numba.readthedocs.io/).

### Environment interpolation

The sound speed is given on a range-depth grid ({py:class}`~pygenray.environment.OceanEnvironment2D`).

- **Sound speed and its depth derivative.**
  - The derivative {math}`\partial c / \partial z` is precomputed on the same grid with second-order centered finite differences ([`xarray.DataArray.differentiate`](https://docs.xarray.dev/en/stable/generated/xarray.DataArray.differentiate.html)).
  - Both {math}`c` and {math}`\partial c/\partial z` are evaluated at the ray position by bilinear interpolation ({py:func}`~pygenray.integration_processes.bilinear_interp`).
  - Outside the grid the nearest cell is extrapolated linearly.
  - Because the interpolated field is only piecewise smooth, the right-hand side of the ray equations has kinks at grid lines. This sets a floor on how closely two different step sequences can agree.
- **Bathymetry.**
  - Water depth along the path is interpolated linearly ({py:func}`~pygenray.integration_processes.linear_interp`).
  - The bottom angle {math}`\beta = \arctan(dh/dx)` is computed with {py:func}`numpy.gradient` and interpolated with a cubic {py:class}`scipy.interpolate.interp1d`.
- **Earth curvature.** By default ({code}`flat_earth_transform=True`) the sound speed and bathymetry are mapped with an earth-flattening transformation ({py:meth}`~pygenray.environment.OceanEnvironment2D.flat_earth_transform`, WGS-84), so that the 2-D range-depth problem accounts for the curvature of the earth.

### Numerical integration

Each ray is integrated with {py:func}`scipy.integrate.solve_ivp` using its default method, `RK45`: an explicit Runge-Kutta method of order 5(4) (Dormand-Prince) with adaptive step size. The step size is chosen so that the estimated local error of every state variable stays below `atol + rtol * |y|`. Defaults are `rtol = 1e-9` and `atol` = {py:data}`~pygenray.launch_rays.DEFAULT_ATOL`. Both can be set on {py:func}`~pygenray.launch_rays.shoot_rays`, {py:func}`~pygenray.launch_rays.shoot_ray`, {py:func}`~pygenray.eigenrays.find_eigenrays` and {py:func}`~pygenray.arrivals.get_arrivals`.

**Integration tolerances.**
- `atol` may be a scalar or a length-3 sequence with one value per state variable, in the order [travel time (s), depth (m), ray parameter (s/m)].
- The ray parameter is of order {math}`10^{-4}` s/m, so a scalar `atol` mostly leaves it uncontrolled. A per-variable `atol` controls it explicitly.

**Boundaries as events.** A ray is integrated in segments (`_shoot_ray_segment` in {py:mod}`pygenray.launch_rays`). Each segment runs from the current range toward the receiver range, and stops early when one of four terminal events fires. The events are passed to {py:func}`~scipy.integrate.solve_ivp` through its `events` argument:

| Event | Fires when | Action |
|---|---|---|
| {py:func}`~pygenray.integration_processes.surface_bounce` | ray is above the surface ({math}`z < 0`) and heading up | reflect: {math}`\theta \rightarrow -\theta` |
| {py:func}`~pygenray.integration_processes.bottom_bounce` | ray is below the bottom ({math}`z > h(x)`) and heading down | reflect: {math}`\theta \rightarrow 2\beta - \theta` |
| {py:func}`~pygenray.integration_processes.vertical_ray` | {math}`\lvert\theta\rvert > 89.999^\circ` | terminate the ray |
| {py:func}`~pygenray.integration_processes.ray_bounding_box_event` | ray leaves the sound speed grid | terminate the ray |

- **Locating an event.** `solve_ivp` checks the event functions at the end of each step. When one changes sign, it finds the crossing with a root finder on the step's interpolating polynomial.
- **Reflecting the ray.** At a reflection, the ray angle is recomputed from {math}`\theta = \arcsin(c \, p_z)`. The reflection rule in the table is applied, and the ray parameter is reset to {math}`p_z = \sin(\theta_{new})/c`. Integration then restarts from the reflection point.
- **Counting.** Surface and bottom reflections are counted (`n_surfs`, `n_botts`).
- **Failed rays.** A ray that would reflect to {math}`\lvert\theta\rvert > 90^\circ` (backwards) is terminated by default (`terminate_backwards=True`). Terminated rays are dropped from a ray fan.

**Saving the ray path.** Every segment is solved with `dense_output=True`, so the solver's own interpolant is available between steps. The ray state is evaluated on a uniform range grid of `num_range_save` points from that interpolant, which keeps the integration's accuracy. The final state at the receiver range is stored exactly.

**Ray fans.** {py:func}`~pygenray.launch_rays.shoot_rays` integrates each launch angle independently. Large fans are distributed over processes with {py:mod}`multiprocessing`, with the environment arrays placed in shared memory.

### Eigenrays

An eigenray connects the source to a receiver depth {math}`z_r` at the receiver range. {py:func}`~pygenray.eigenrays.find_eigenrays` finds them from a ray fan:

1. **Bracketing.** For each receiver depth, adjacent rays in the fan whose end depths lie on opposite sides of {math}`z_r` bracket an eigenray.
2. **Root finding.** Each bracket {math}`[\theta_1, \theta_2]` with end depths {math}`z_1, z_2` is refined with the [regula falsi](https://en.wikipedia.org/wiki/Regula_falsi) (false position) method:

   ```{math}
   \theta_{new} = \theta_1 - (z_1 - z_r)\frac{\theta_2 - \theta_1}{z_2 - z_1}
   ```

   A ray is shot at {math}`\theta_{new}` and replaces whichever bracket end is on the same side of {math}`z_r`. This repeats until the end depth is within `ztol` of {math}`z_r`, or `max_iter` iterations are reached, in which case the bracket is reported as failed.

A bracket that straddles a jump in end depth, for example where neighbouring rays have different numbers of bounces, contains no root and fails. These failures are recorded in `failed_eray_theta_brackets`.

### Arrivals and the endpoint correction

An eigenray found by root finding ends within `ztol` of the receiver depth, not exactly at it. {py:func}`~pygenray.arrivals.get_arrivals` (ray fan → eigenrays → correction) moves each eigenray's end point onto the receiver depth, sliding it along the timefront with a first-order correction.

At fixed range, the travel time of the timefront through a point varies with depth as the vertical component of the slowness vector (the eikonal relation):

```{math}
\frac{\partial \tau}{\partial z} = p_z
```

So an eigenray that ends at depth {math}`z_{raw}` with travel time {math}`t_{raw}` and ray parameter {math}`p_{raw}` arrives at receiver depth {math}`z_{rx}` at

```{math}
:label: eq-arrival-correction
t = t_{raw} - p_{raw} \, (z_{raw} + z_{rx})
```

written in the stored convention ({math}`z_{raw}, p_{raw}` negative down, {math}`z_{rx}` positive), so {math}`z_{raw} + z_{rx}` is the depth miss.

- **Error.** The neglected term is the timefront curvature, about {math}`\frac{1}{2} \frac{\partial p_z}{\partial z} \, \text{miss}^2`.
  - `ztol` therefore sets the size of the linearization, and the error grows as `ztol`².
  - `ztol` does not set the accuracy of the arrival time directly.
- **Validity.** The correction is not valid if a caustic or cusp of the timefront, or a boundary, lies between the traced end depth and the receiver.
- **What is corrected.** Only travel time and depth.
  - The ray parameter and received angle of each arrival are the traced values at {math}`z_{raw}`, a zeroth-order approximation with error ≈ {math}`\partial p_z/\partial z \cdot \text{miss}`.
  - The raw values are kept as `t_raw` and `z_raw` on the {py:class}`~pygenray.ray_objects.Arrivals` object.
  - {py:meth}`~pygenray.ray_objects.Arrivals.plot_correction` shows the correction applied to each arrival.

### References

[Colosi2016] Colosi, J. A. (2016). *Sound Propagation through the Stochastic Ocean*, Cambridge University Press, 443 pages.

## Indices and tables
- {ref}`genindex`
- {ref}`modindex`
- {ref}`search`
