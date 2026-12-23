# Handoff: make `find_eigenrays()` scale with CPU count

**Status:** not started. **Branch base:** `benchmark` @ `6c0e02b` (adds `pygenray --benchmark`).
**Author of this note:** Claude session of 2026-10-07, for a future agent.
**File to change:** `src/pygenray/eigenrays.py` (plus tests). Read `CLAUDE.md` first
(use `uv`, the sign conventions, and the Numba/multiprocessing notes all apply).

## 1. Problem

With more CPUs, the eigenray root-finding stage of the pipeline gets **slower**. Measured
with `pygenray --benchmark` (default mode, 64-CPU AMD EPYC 9355P, 32 physical cores).
Setup: 1000-ray fan over ±15°, source at 1000 m, receiver at 100 km, 10 receiver depths
from 500 to 4000 m. Times are medians of 3 repeats:

| tier  | brackets (tasks) | depths that spawn a pool | eigen stage, 1 CPU | eigen stage, 64 CPUs |
|-------|------------------|--------------------------|--------------------|----------------------|
| const | 111              | 10                       | 7.3 s              | **26.9 s**           |
| munk  | 42               | 1                        | 1.7 s              | 3.4 s                |
| gm    | 68               | 8                        | 18.6 s             | **27.2 s**           |

By contrast, the ray fan stage (`shoot_rays`) did get faster on the same runs: from
4.3 s to 3.0 s (const) and from 24.6 s to 3.6 s (gm).

Caveat: another heavy job was running during that benchmark (load average 15–270 on 64
CPUs). The sign of the effect, slower with more CPUs, is far larger than that noise. Still,
re-measure on an idle machine before and after your change (section 6).

## 2. How the current code works (`src/pygenray/eigenrays.py`)

`find_eigenrays(rays, receiver_depths, source_depth, source_range, receiver_range,
num_range_save, environment, ztol=1, max_iter=20, num_workers=None, **kwargs)`

- Line ~62: `for rd_idx, receiver_depth in enumerate(receiver_depths):` runs once per
  receiver depth.
  - It finds bracketing ray pairs from sign changes of `rays.zs[:, -1] + receiver_depth`.
    `rays.zs` is negative-down; `receiver_depth` is positive-down.
  - It computes the first regula falsi launch angle for each bracket.
  - Line ~123: if a depth has more than 5 brackets, it builds `args_list` and opens a
    **new** `mp.get_context("spawn").Pool(num_workers)` (line ~150). It then runs
    `pool.imap(_find_single_eigenray, args_list)`. **That means one pool per receiver
    depth.**
  - Otherwise it runs the brackets serially in-process.
- `_find_single_eigenray(args)` (line ~206): the regula falsi loop. Each iteration calls
  the **public** `pr.shoot_ray(...)`, which:
  - calls `_unpack_envi(environment)` every time, i.e. xarray `.values` plus
    `differentiate("depth")` on the full sound speed grid (about 4 ms for the GM tier);
  - mirrors the environment for backwards shots;
  - flips the launch angle sign.
  On convergence, `_find_single_eigenray` flips `ray.launch_angle` back to the user
  convention.
- Every task tuple contains the whole `environment` object. It is pickled per task and
  sent through the pool pipe: **24 MB per task for the GM tier** (0.3 MB for munk, about
  0 for const).
- At the end it builds `pr.EigenRays(receiver_depths, erays_dict, environment,
  num_eigenrays, num_eigenrays_found, failed_eray_theta_brackets)`.
  - `erays_dict` and `num_eigenrays_found` are keyed by `rd_idx`.
  - `num_eigenrays` is keyed by the `receiver_depth` **value**. This inconsistency
    already exists; preserve it.

## 3. Root causes, in order of impact

1. **One pool per receiver depth.** Each spawn pool costs about 0.6 s with 1 worker and
   about 2.5 s with 64 workers before every worker is running. Workers come up roughly
   one at a time; see `timelines.png` from the benchmark. Each worker also pays
   100–300 ms of Numba cache loading on its first ray. With 10 depths that is about
   25 s of pure startup at 64 CPUs, which matches the const result above. Since const
   pickles almost nothing, startup alone explains most of the slowdown.
2. **Too little work per pool.** Each depth has only about 4–15 brackets, so at most that
   many of the 64 workers do anything, and the whole pool start is paid for a few
   seconds of work.
3. **The environment is pickled per task.** For the GM tier that is 68 tasks × 24 MB,
   about 1.6 GB through pipes, plus unpickling it in the worker.
4. **The environment is re-unpacked on every regula falsi iteration** via
   `pr.shoot_ray` → `_unpack_envi`. That is about 4 ms × (≈5 iterations) per bracket on
   GM. It is minor for one bracket but it multiplies, and it also slows the serial path.

## 4. Proposed design

Goal: **one pool per `find_eigenrays` call, at most**, with the environment shared
through the existing shared-memory helpers.

1. **Collect brackets for all depths first.** Move the bracket discovery (sign changes,
   `z1s/z2s/theta1s/theta2s`, initial regula falsi angle) out of the per-depth parallel
   section. Build one flat task list. Each task carries
   `(rd_idx, k, z1, z2, theta1, theta2, theta_rf, receiver_depth)` plus the shared
   scalar settings.
2. **Decide serial vs parallel once**, based on the total number of tasks (keep a small
   threshold like the current `> 5`, applied to the total).
3. **Share the environment instead of pickling it.**
   - Unpack it once with `_unpack_envi(environment, flatearth=...)`.
   - Mirror it for backwards shots exactly as `shoot_rays` does (`_mirror_envi_arrays`,
     negated source/receiver ranges).
   - Put the arrays in shared memory with `pr._init_shared_memory(...)`.
   - Workers attach with `pr._unpack_shared_memory(array_metadata)`, as
     `_shoot_single_ray_process` does in `src/pygenray/launch_rays.py`.
   - Use the same `try/finally` cleanup as `shoot_rays`: `unlink()` and `close()` every
     segment. `shoot_rays` also sleeps 0.1 s before cleanup; keep that or justify
     removing it.
4. **Make the worker loop call the low-level integrator, not `pr.shoot_ray`.** Build
   `y0 = [0, source_depth, sin(radians(theta_internal)) / c]`, where `c` comes from
   `pr.bilinear_interp` at the source. Call `_shoot_ray_array(...)` then
   `_interpolate_ray(...)`, building `pr.Ray(..., nfev=sum(s.nfev for s in sols))`.
   `_shoot_single_ray_process` already does exactly this per ray, so reuse it inside
   the regula falsi loop if convenient: it takes `y0` and `array_metadata`.
   - **Sign conventions** (see CLAUDE.md):
     - `rays.thetas` and the regula falsi angles are in the user convention (positive =
       toward the surface). The internal ODE angle is `-theta`.
     - `_shoot_single_ray_process` does **not** set `launch_angle`. Set
       `ray.launch_angle = theta_user` on the returned eigenray. The old code ended in
       the user convention via a double flip; check the final value matches.
     - For backwards shots, un-mirror the ranges (`ray.r = -ray.r`) as `shoot_rays`
       does.
   - Pass through the `**kwargs` that matter today: `rtol`, `terminate_backwards`,
     `debug`, `flatearth`. `flatearth` is consumed by `_unpack_envi` in the parent, the
     rest go to the integrator.
5. **Reassemble deterministically.** Use `pool.imap` (ordered) or sort by `(rd_idx, k)`.
   Then fill `erays_dict[rd_idx]` in bracket order, `num_eigenrays_found`, and
   `failed_eray_theta_brackets`.
6. **Fix the stale-index bug while you're there.** In the current parallel branch, the
   failure path does `failed_eray_theta_brackets[rd_idx].append((theta1s[k],
   theta2s[k]))` with `k` left over from the earlier loop. It must use the failed task's
   own bracket. Carrying `k` in the result fixes this.
7. **Serial path:** unpack the environment once and run the same worker function
   in-process (no pool), so serial and parallel share one code path. This is the
   pattern `benchmark/runner.py::run_fan` uses.

### Optional follow-ups (ask the user before doing these)
- **Pool reuse across calls.** Accept an optional `pool=` argument in `shoot_rays` and
  `find_eigenrays` so a caller can reuse one pool for the fan and the eigenrays. This
  removes the second startup entirely, but it changes the public API.
- **`chunksize`.** `imap` uses chunksize 1. With ~100 tasks of 5 iterations × 4–30 ms
  each, that's fine; don't tune it without measurements.
- **Load balance.** Tasks vary in cost (bottom-bouncing and steep rays cost more).
  Submitting the most expensive-looking brackets first (e.g. steepest launch angles)
  can trim the tail at high CPU counts.

## 5. Tests: write characterization tests BEFORE refactoring

There are currently **no tests for `find_eigenrays`**. Add `tests/test_eigenrays.py`
first, run it against the current code, and only then refactor.

- Use `pygenray.benchmark.environments.build_environment("munk")`, which is fast (≈6 ms
  per ray), or the helpers in `tests/test_physics.py`. Use a small fan (≥70 rays so
  `shoot_rays` goes parallel, or call it with `n_processes=1`), and receiver depths
  chosen so at least one depth has >5 brackets and one has ≤5. That exercises both
  current branches.
- Assert:
  - every returned eigenray satisfies `|ray.z[-1] + receiver_depth| < ztol`;
  - the counts `num_eigenrays` and `num_eigenrays_found` per depth;
  - the sorted launch angles per depth, against values recorded from the current code;
  - the sign of `launch_angle` is in the user convention: an up-going eigenray has a
    positive launch angle;
  - serial (`num_workers=1`, or brackets ≤ threshold) and parallel (`num_workers=2`)
    give identical results.
- Add one backwards-shot case (`receiver_range < source_range`).
- Add one case that forces a failed bracket, e.g. `max_iter=0` with a tight `ztol`.
  Assert `failed_eray_theta_brackets` holds the correct bracket. This currently fails
  in the parallel branch because of the stale-`k` bug: mark it `xfail` before the fix,
  then remove the marker.
- Keep the suite fast. `uv run pytest tests/` takes about 13 s today, of which ~5 s is
  the benchmark smoke test.

## 6. How to measure

```bash
uv run pytest tests/
uptime                                    # make sure the machine is idle first
uv run pygenray --benchmark --tiers const,gm --cpus 1,64 --repeats 3 --out dev/bench-before
# ... make the change ...
uv run pygenray --benchmark --tiers const,gm --cpus 1,64 --repeats 3 --out dev/bench-after
```

Compare the `eigen s` column of the end-to-end table and `results.json →
tiers.<tier>.end_to_end`. The report warns if the load average was high. If the warning
appears, the numbers aren't trustworthy.

For a faster loop, call `pygenray.benchmark.runner.run_end_to_end(env, p, cfg)` directly
with `cfg = BenchmarkConfig.for_mode("default", tiers=("const",), cpus=(1, 64))`.

**Acceptance criteria**
- The eigen stage at N CPUs is faster than at 1 CPU on both `const` and `gm`. Expected:
  roughly one pool startup (≈2–3 s at 64 CPUs) plus about `T_1CPU / min(N, n_brackets)`.
- Results are identical to the pre-change characterization tests.
- `find_eigenrays` spawns at most one pool per call.

## 7. Gotchas

- Pools use the `spawn` context everywhere. Worker functions must be module-level and
  importable, and nothing relies on inherited global state.
- `tqdm` bars and `print`s in `find_eigenrays` / `_find_single_eigenray` are part of
  current behaviour. Keep one progress bar over the flat task list. The benchmark
  silences fds 1 and 2 around these calls, so output changes won't break it.
- `EigenRays.__init__` (`ray_objects.py`) builds a `RayFan` per depth from
  `eigenray_dict[ridx]` and needs `launch_angle` and `source_depth` set on every `Ray`.
  `_shoot_single_ray_process` sets `source_depth` but not `launch_angle`.
- `EigenRays` computes received angles with the **non**-flat-earth `sound_speed`,
  regardless of `flatearth`. That's existing behaviour; don't change it in this task.
- The commented-out block (a triple-quoted string in the depth loop, "checks if ray fan
  already contains ray within depth tolerance") is dead code that the author plans to
  remove. Leave it or delete it, but don't revive it.
- `benchmark/runner.py::run_fan` copies the multiprocessing branch of `shoot_rays`. If
  you refactor shared helpers in `launch_rays.py`, keep that copy in sync.
  `tests/test_benchmark.py::test_serial_fan_matches_shoot_ray` guards it.

## 8. Unrelated bug noticed (separate task)

`RayFan.__add__` (`ray_objects.py`) rebuilds `Ray`s with
`y=np.array([ts, zs, ps])`, without the sign flip that `__getitem__` applies
(`-zs`, `-ps`). As a result, the depths and ray parameters of a summed fan come out with
the wrong sign.
