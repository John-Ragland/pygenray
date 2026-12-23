# Eigenray travel times carry ~2.5 ms of solver noise — explanation and proposed fix

*Written 2026-12-04 for John Ragland. Based on two scratch investigations run against the
NESCAFE23 real-data inversion (`n23_inversion_ragland`, transmission 0 at the paper run's starting
point, plus a perturbation study on tx 6 and tx 21). Scripts and plots live in the session
scratchpad (`bathy_sens/`, `lm_test/`) and will not survive a cleanup; the numbers below are the
record.*

## 1. What we saw

- Changing the bathymetry profile by **0.2–2.3 cm** (cache version 2 → 3) moved modelled
  travel times by up to **5.7 ms per arrival**. Physics predicts **microseconds**.
- Rigid bottom offsets of 1 mm, 1 cm and 10 cm all changed travel times by about the **same
  ~2.3 ms rms**, regardless of size.
- Perturbing the model parameters by a relative 10⁻¹² changed per-arrival residuals by up to
  5 ms and made the Newton decrement λ² swing between 0.4 and 1.9 on a single transmission.
- Re-tracing an identical setup is **bit-exact**, so this is not randomness in the code. It is
  extreme sensitivity to the input.

![Bathymetry v2 vs v3](eigenray_endpoint_correction_figures/bathymetry_v2_v3.png)

*Figure 1. The bathymetry change that started this. Top: the v2 and v3 profiles of the 25 m grid
along the tx 0 path (vertical line: receiver range). Second panel: v3 − v2 depth, 0.2–2.3 cm.
Bottom two panels: the bottom slope pygenray uses to reflect rays (cubic, solid) and the slope
of the piecewise-linear depth used to detect bounces (dashed), and their v3 − v2 difference
(hundredths of an arcsecond). A change this small should move travel times by microseconds.*

## 2. Cause

`find_eigenrays` finds the ray that lands on the receiver by regula falsi on the launch angle. It
stops as soon as the ray's end depth is within `ztol` of the receiver depth (the inversion uses
`ztol = 10 m`). The ray it returns is then used **as is**: its travel time is the time at the
*ray's* end depth, not at the receiver.

That alone would just be a fixed offset, except for two things:

1. **The time error is large.** At fixed range, travel time changes with depth at the rate of
   the ray's vertical slowness, p_z = sin θ / c. For these arrivals that is **0.11–0.39 ms per
   metre** of miss, so ±10 m of allowed miss is **±1–4 ms**.
2. **The miss is effectively random.** Between launch angles only 2×10⁻⁵° apart, a ray's end
   depth jumps by about ±100 m. This happens over a flat bottom too, and even for rays that never
   touch the bottom, and it shrinks as the integrator tolerance is tightened. Regula falsi
   therefore stops at an essentially arbitrary point in the ±10 m window. Any change to the
   inputs, even 1 mm of bottom, lands each arrival somewhere else in that window.

The (time, end-depth) pairs of all these jittery rays still lie on one smooth **timefront**
(residual from a quadratic fit: 0.1–0.7 µs). The timefront is well determined. Only *which*
launch angle you happen to land on is noisy.

![End-depth miss vs launch angle, and timefront residuals](eigenray_endpoint_correction_figures/endpoint_miss_and_timefront.png)

*Figure 2. Two tx 0 arrivals: a bottom-bouncing one (`+6_b3s3`, top) and a purely refracted one
(`+8_b0s0`, bottom). Left: end-depth miss for 400 rays across ±2 millidegrees of launch angle,
for the real (v2) bottom at three integrator tolerances (`rtol`) and for a flat 5000 m bottom. The
miss jumps by tens to hundreds of metres between neighbouring rays, even for the refracted ray
and over the flat bottom, and the jumps shrink as `rtol` is tightened. Right: each ray's travel
time minus a quadratic fit in miss. At `rtol = 1e-9` (the inversion's setting) the residual is
0.05–0.75 µs, so every ray sits on one smooth timefront. The fitted slope dt/dz (legend) is the
p_z the correction uses.*

Tightening `ztol` does not help: at `ztol = 0.01 m`, regula falsi failed to converge for 38 of
40 rays, because the end-depth-vs-angle curve is too noisy to root-find that finely.

## 3. Proposed fix

When an eigenray is accepted, **slide its end point along the timefront onto the receiver
depth**:

  t_receiver = t_end + p_z · (z_receiver − z_end)

(using the ray's own vertical slowness p_z at its end point), and record the miss that was
corrected. Every downstream user of eigenray times then gets the corrected time with no code
change of its own.

Results with the correction, same tests as above:

| test | raw (today) | corrected | physics prediction |
|---|---|---|---|
| 1 mm rigid bottom offset | 2.17 ms rms | 3.1 µs | 3.4 µs |
| 1 cm | 2.41 ms | 33.8 µs | 33.8 µs |
| 10 cm | 2.33 ms | 0.339 ms | 0.338 ms |
| 1 m | 4.03 ms | 3.391 ms | 3.382 ms |
| v2 → v3 bathymetry, reference arrival | −1.785 ms | +2.4 µs | — |
| repeated trace with a 10⁻¹² perturbation | up to 5 ms | ~4 µs | 0 |

Corrected times change linearly, antisymmetrically and physically, with a noise floor of about
1–3 µs.

![Rigid bottom offsets: raw vs corrected vs physics](eigenray_endpoint_correction_figures/rigid_bottom_offsets.png)

*Figure 3. tx 0, at the saved starting model, for the 32 bottom-bouncing arrivals. Left: travel-time
change per arrival for rigid bottom offsets of 1 mm to 1 m. Raw times (red) jump by ~0.1–10 ms
whatever the offset. Corrected times (blue) scale with the offset and match the physics
prediction 2·Σ sin θ_g / c_b (black). Right: the same per arrival against bounce count, for +1 m
(raw: filled red; corrected: blue; physics: ×) and for the cm-level v2 → v3 bathymetry change
(raw: open orange, up to ±6 ms; corrected: green, ≈ 0).*

Two supporting changes:

- **Keep near-miss rays instead of discarding them.** Today a ray that does not get within
  `ztol` in `max_iter` iterations is dropped, so that arrival disappears from the inversion at
  some parameter values and not others. With the correction in place, the best ray found can be
  kept (and corrected) as long as its miss is modest (proposed: up to 2 × `ztol`). Arrivals
  appearing and disappearing between iterations was one of the two remaining causes of λ²
  jumps.
- **A small bookkeeping bug**: in the parallel branch, failed brackets are recorded with a stale
  loop index, so `failed_eray_theta_brackets` lists the wrong brackets.

## 4. Assumptions and simplifications in the physics

The correction is standard ray-theory practice, but it rests on these assumptions:

1. **Eikonal gradient.** In ray theory the travel-time field τ(r, z) has gradient equal to the
   slowness vector, so ∂τ/∂z at fixed range is the ray's vertical slowness p_z. This is exact
   within geometric acoustics, the same approximation the ray tracer already makes.
2. **The timefront is locally straight over the miss.** The correction is first order. The
   neglected term is about ½ · (∂p_z/∂z) · miss², i.e. timefront curvature. Measured residual
   error: 1–3 µs for misses up to ~10 m. With the proposed 2 × `ztol` fallback (≤ 20 m), the
   error grows roughly 4× and should still be ≲ 10 µs. This is a point to verify.
3. **No caustic, cusp or boundary between the ray's end and the receiver.** Near a timefront
   cusp, where two branches meet and ∂p_z/∂z blows up, a linear extrapolation can be wrong or
   can land on the wrong branch. The same applies if the surface or bottom lay between z_end
   and the receiver. For receivers near 1100 m on a 150 km path and misses ≤ 20 m, this holds
   for the arrivals used. The ray id (turning points, bounces) of the traced ray is kept, so an
   arrival can't silently change branch.
4. **Only the end-point time and depth are corrected.** The rest of the stored ray path is the
   path actually traced, which ends up to ~10–20 m from the receiver over a 150 km path.
   Anything computed by integrating along the path (sound-speed sensitivity kernels for the
   Jacobian, turning depths, bounce positions) uses that path. Its effect is first order in
   miss/path length and negligible. The arrival angle and ray parameter are left as traced.
5. **The launch angle stays noisy.** The reported launch angle of an eigenray still jitters at
   the ~10⁻³° level. The correction makes times independent of that jitter, not the angle. For
   the inversion, the source-depth Jacobian uses the slowness at the source, which changes by a
   negligible ~10⁻⁵ relative amount.
6. **The underlying noise is not explained.** We did not establish whether the end-depth jitter
   is pure integration error amplified by sensitive (possibly chaotic) ray dynamics, or partly
   caused by how bounces are detected. pygenray's surface/bottom event functions are ±1 step
   functions, and bounces are detected against a piecewise-linear bottom but reflected with a
   cubic-interpolated slope. The correction makes travel times insensitive to it either way.
   Amplitudes, which this jitter would affect, are not used here.

## 5. Not covered by this fix

- **Two eigenrays with the same id.** On tx 6, two distinct eigenrays share the label
  `-6_b0s0` and differ by 3.4 ms. Which one is kept is decided in `acoustic_inversion`
  (smallest |launch angle|), and can flip from iteration to iteration. This is a separate,
  downstream issue.
- **The bottom-depth Jacobian column** in the inversion uses the wrong formula and overstates
  the bottom sensitivity about 2× (measured 1.7 ms/m rms at tx 0, versus the documented
  4 ms/m). Also downstream.
- **tx 21's poor convergence** is a genuine ~10 ms misfit plus arrivals flipping in and out, not
  solver noise.

## 6. Consequences for the inversion and paper

- About 2.5 ms of the ~4–5 ms residual rms in the current runs is this solver noise. Residual
  statistics, the χ²/n, the per-arrival σ (3.5 ms), the λ² plateau and the bottom-sensitivity
  statement should all be re-derived after rerunning with the fix.
- The λ² plateau of ~2–4 is very likely set mainly by this noise. After the fix, a simple
  convergence test (λ² < 1 at the selected iterate) should be achievable for typical
  transmissions; this needs confirming with a corrected Gauss–Newton run. Damping
  (Levenberg–Marquardt) did not help while the noise was present: it only shrinks the steps.

![Newton decrement across iterates](eigenray_endpoint_correction_figures/newton_decrement_iterates.png)

*Figure 4. Gauss–Newton Newton decrement λ² per forward trace, starting from iterate 2 of the
correlated-C_d E12 run, for tx 21, 0, 6 and 13 (black: uncorrected GN). λ² wanders around a
plateau rather than decreasing; the dotted line is the proposed λ² < 1 test. tx 21 also shows
Levenberg–Marquardt (red) and a GN run with the miss correction applied in the scratch driver
(green). Both were stopped early, so they are indicative only, and tx 21 has a genuine ~10 ms
misfit on top of the noise. A full corrected GN run on these four transmissions is still to do.*

## 7. Decision needed

pygenray is shared by every project in the NESCAFE23 workspace through a single lock file,
including `n23_fluctuations_ragland` (public, submitted). Options:

- **Correction on by default** (recommended: it is a correctness fix). Check whether the
  fluctuations results move, and if needed pin the old pygenray commit in that repo's own
  `pyproject.toml` for its standalone reproduction.
- **Off by default**, turned on only in the inversion config.
