# Benchmark

`pygenray --benchmark` measures how well ray tracing parallelizes on the current machine,
and how long a full ray fan → eigenray pipeline takes on 1 CPU and on all CPUs.

```bash
pygenray --benchmark                  # default, ~15-20 min on a 64-core node
pygenray --benchmark --quick          # ~1 min smoke test (const + munk tiers, 1 repeat)
pygenray --benchmark --full           # 1 h+ (5 repeats, larger fans)
pygenray --benchmark --tiers gm --cpus 1,8,32 --repeats 5 --out my_run
```

Run it on an otherwise idle machine: other load silently distorts scaling results, and the
report prints a warning when the load average is high before a tier starts.

## Environment tiers

Integration cost of the adaptive-step solver depends strongly on the environment, so every
measurement is repeated for three tiers that share the same geometry (0-100 km,
source at 1000 m, flat bottom at 4800 m, fan of ±15°):

| tier    | sound speed                                     | grid (range × depth) |
|---------|-------------------------------------------------|----------------------|
| `const` | constant 1500 m/s                               | 11 × 101             |
| `munk`  | range-independent Munk profile                  | 11 × 1001 (Δz = 5 m) |
| `gm`    | Munk + Garrett-Munk (GM81) internal-wave field  | 1001 × 1001 (Δr = 100 m, Δz = 5 m) |

Per-ray wall time is also normalized by the number of ODE right-hand-side evaluations
(`Ray.nfev`), which is comparable across tiers.

The GM field is a single frozen, seeded realization stored in `pygenray/data/gm_field.npz`:
GM81 parameters (E = 6.3e-5, j* = 3, N₀ = 5.2e-3 rad/s, B = 1.3 km), exponential
stratification N(z) = N₀ exp(−z/B), WKB vertical modes 1-50, horizontal wavelengths 1-100 km,
and δc = c (μ/g) N² ζ with μ = 24.5. Regenerate it with
`python -m pygenray.benchmark.gm_field` (see {mod}`pygenray.benchmark.gm_field`).

## Measurements

- **Strong scaling**: fixed fan size at CPU counts 1, 2, 4, …, N.
  Speedup = T_serial / T_p, efficiency = speedup / p.
- **Weak scaling**: fixed rays per CPU. Efficiency = T_serial / T_p.
- **Serial vs Pool(1)**: the serial baseline runs the identical per-ray worker in-process,
  so the difference to `Pool(1)` is pure multiprocessing overhead.
- **Distribution metrics** from per-ray timestamps: pool startup and ramp (time until every
  worker is busy), utilization, load imbalance (max/mean worker busy time), per-ray time,
  extra cost of each worker's first (cold) ray, and µs per RHS evaluation per CPU count.
- **End-to-end**: public `shoot_rays()` then `find_eigenrays()` at 1 and N CPUs, timed per
  stage, including pool startup as users pay it.

All timings are medians over repeats; one warm-up ray populates the Numba cache before timing.

## Output

The output directory contains `results.json` (configuration, host metadata including CPU
model, physical core count and git commit, all metrics) and figures: `scaling.png`,
`timelines.png` (worker Gantt chart at N CPUs), `ray_times.png` and `end_to_end.png`.
