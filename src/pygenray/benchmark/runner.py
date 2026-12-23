"""
Benchmark measurements: multiprocessing scaling of ray fans and end-to-end
ray fan -> eigenray timing.

The scaling sweep mirrors the parallel branch of :func:`pygenray.shoot_rays`
(shared-memory environment, ``spawn`` Pool, ``imap`` with chunksize 1) but wraps
the per-ray worker with timestamps, so that pool startup, load balance and
per-ray cost can be separated. The serial baseline runs the identical per-ray
worker in-process, so ``Pool(1) - serial`` is pure multiprocessing overhead.

The end-to-end benchmark calls the public :func:`pygenray.shoot_rays` and
:func:`pygenray.find_eigenrays` unmodified.
"""

import contextlib
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field, asdict
from functools import partial

import numpy as np

import pygenray as pr
from pygenray.launch_rays import _shoot_single_ray_process, _unpack_envi
from pygenray.benchmark.environments import TIERS, build_environment
from pygenray.eigenrays import _PARALLEL_THRESHOLD

SERIAL = 0  # n_processes value meaning "in-process, no pool"


def available_cpus():
    """Number of CPUs this process may run on (respects affinity / SLURM cpusets)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def default_cpu_counts(n_cpus):
    """Powers of two below ``n_cpus``, plus ``n_cpus`` itself."""
    counts = []
    p = 1
    while p < n_cpus:
        counts.append(p)
        p *= 2
    counts.append(n_cpus)
    return tuple(counts)


@dataclass
class BenchmarkConfig:
    """
    Benchmark configuration. Use :meth:`for_mode` to get a preset.

    Ray fans span ``±max_angle`` degrees from a source at ``source_depth`` and
    are integrated to ``receiver_range``.
    """

    mode: str = "default"
    tiers: tuple = TIERS
    cpus: tuple = None
    repeats: int = 3
    strong_rays: dict = field(
        default_factory=lambda: {"const": 2048, "munk": 2048, "gm": 1024}
    )
    weak_rays_per_cpu: int = 32
    e2e_rays: int = 1000
    e2e_receiver_depths: tuple = tuple(np.linspace(500.0, 4000.0, 10))
    e2e_cpus: tuple = None
    source_depth: float = 1000.0
    receiver_range: float = 100e3
    max_angle: float = 15.0
    num_range_save: int = 1000

    def __post_init__(self):
        n = available_cpus()
        if self.cpus is None:
            self.cpus = default_cpu_counts(n)
        self.cpus = tuple(sorted(set(int(p) for p in self.cpus)))
        if self.e2e_cpus is None:
            self.e2e_cpus = tuple(sorted({1, max(self.cpus)}))
        self.tiers = tuple(self.tiers)
        unknown = set(self.tiers) - set(TIERS)
        if unknown:
            raise ValueError(f"Unknown tiers {sorted(unknown)}, expected {TIERS}")
        if min(self.cpus) < 1:
            raise ValueError("CPU counts must be >= 1")

    @classmethod
    def for_mode(cls, mode, **overrides):
        """
        Preset configurations.

        - ``quick``: smoke test, ~1 min. Easy tiers, 1 repeat, small fans.
        - ``default``: ~15-20 min on a 64-core node. All tiers, 3 repeats.
        - ``full``: 1 h+. All tiers, 5 repeats, larger fans.
        """
        presets = {
            "quick": dict(
                tiers=("const", "munk"),
                repeats=1,
                strong_rays={"const": 512, "munk": 512, "gm": 256},
                weak_rays_per_cpu=8,
                e2e_rays=200,
                e2e_receiver_depths=(1000.0, 2500.0, 4000.0),
            ),
            "default": {},
            "full": dict(
                repeats=5,
                strong_rays={"const": 8192, "munk": 8192, "gm": 4096},
                weak_rays_per_cpu=64,
                e2e_rays=2000,
                e2e_receiver_depths=tuple(np.linspace(250.0, 4500.0, 20)),
            ),
        }
        if mode not in presets:
            raise ValueError(f"Unknown mode {mode!r}, expected {sorted(presets)}")
        kwargs = {**presets[mode], **{k: v for k, v in overrides.items() if v is not None}}
        return cls(mode=mode, **kwargs)

    def to_dict(self):
        d = asdict(self)
        d["e2e_receiver_depths"] = [float(z) for z in self.e2e_receiver_depths]
        return d


# ---------------------------------------------------------------------------
# Ray fan with per-ray timestamps
# ---------------------------------------------------------------------------


def _timed_ray(y0, **kwargs):
    """Pool worker: shoot one ray and return it with start/end timestamps and pid.

    ``time.perf_counter`` is CLOCK_MONOTONIC on Linux, so timestamps are
    comparable across processes.
    """
    t0 = time.perf_counter()
    ray = _shoot_single_ray_process(y0, **kwargs)
    return ray, t0, time.perf_counter(), os.getpid()


def run_fan(environment, n_rays, n_processes, cfg):
    """
    Shoot a ray fan and record per-ray timing.

    Parameters
    ----------
    environment : OceanEnvironment2D
    n_rays : int
        number of rays, evenly spaced over ``±cfg.max_angle``
    n_processes : int
        pool size, or :data:`SERIAL` to run in-process
    cfg : BenchmarkConfig

    Returns
    -------
    run : dict
        wall time plus per-task arrays: ``t0``/``t1`` (seconds since the start
        of the call), ``pid``, ``nfev`` (NaN for dropped rays).
    """
    # internal ODE sign convention (see shoot_rays)
    launch_angles = -np.linspace(-cfg.max_angle, cfg.max_angle, n_rays)

    t_start = time.perf_counter()
    cin, cpin, rin, zin, depths, depth_ranges, bottom_angles = _unpack_envi(environment)
    array_metadata, shms = pr._init_shared_memory(
        cin, cpin, rin, zin, depths, depth_ranges, bottom_angles
    )
    try:
        c = pr.bilinear_interp(0.0, cfg.source_depth, rin, zin, cin)
        y0s = [
            np.array([0, cfg.source_depth, np.sin(np.radians(a)) / c])
            for a in launch_angles
        ]
        worker = partial(
            _timed_ray,
            source_range=0.0,
            source_depth=cfg.source_depth,
            receiver_range=cfg.receiver_range,
            num_range_save=cfg.num_range_save,
            array_metadata=array_metadata,
        )
        if n_processes == SERIAL:
            results = [worker(y0) for y0 in y0s]
        else:
            with mp.get_context("spawn").Pool(n_processes) as pool:
                results = list(pool.imap(worker, y0s))

        rays = []
        for (ray, *_), a in zip(results, launch_angles):
            if ray is not None:
                ray.launch_angle = -a
                rays.append(ray)
        pr.RayFan(rays)
        t_end = time.perf_counter()
    finally:
        for shm in shms.values():
            with contextlib.suppress(Exception):
                shm.unlink()
                shm.close()

    return {
        "n_processes": n_processes,
        "n_rays": n_rays,
        "wall_s": t_end - t_start,
        "t0": np.array([r[1] for r in results]) - t_start,
        "t1": np.array([r[2] for r in results]) - t_start,
        "pid": np.array([r[3] for r in results]),
        "nfev": np.array(
            [np.nan if r[0] is None else r[0].nfev for r in results], dtype=float
        ),
    }


def summarize_run(run):
    """
    Derive distribution metrics from a :func:`run_fan` result.

    Returns
    -------
    summary : dict
        - ``startup_s``: call start -> first ray starts (env unpack, shared
          memory, pool spawn, worker import)
        - ``ramp_s``: call start -> the last worker starts its first ray
        - ``tail_s``: last ray finishes -> call returns (result collection,
          pool teardown)
        - ``utilization``: total ray time / (workers x wall)
        - ``load_imbalance``: max / mean per-worker busy time (1.0 is perfect)
        - ``workers_used``: distinct worker pids that received rays
        - ``ray_median_s`` / ``ray_p90_s``: per-ray wall time, excluding each
          worker's first (cold) ray
        - ``cold_ray_extra_s``: median extra time of a worker's first ray
          (numba cache load) over ``ray_median_s``
        - ``rhs_eval_us``: per-ray time / RHS evaluations, warm rays only
    """
    dt = run["t1"] - run["t0"]
    pids = run["pid"]
    n_workers = max(run["n_processes"], 1)

    unique_pids = np.unique(pids)
    busy = np.array([dt[pids == pid].sum() for pid in unique_pids])
    busy_all = np.concatenate([busy, np.zeros(n_workers - len(unique_pids))])

    first_idx = np.array([np.flatnonzero(pids == pid)[0] for pid in unique_pids])
    warm = np.ones(len(dt), dtype=bool)
    warm[first_idx] = False
    if not warm.any():
        warm[:] = True
    ok = warm & ~np.isnan(run["nfev"])

    ray_median = float(np.median(dt[warm]))
    return {
        "n_processes": run["n_processes"],
        "n_rays": run["n_rays"],
        "wall_s": run["wall_s"],
        "startup_s": float(run["t0"].min()),
        "ramp_s": float(max(run["t0"][pids == pid].min() for pid in unique_pids)),
        "tail_s": float(run["wall_s"] - run["t1"].max()),
        "utilization": float(dt.sum() / (n_workers * run["wall_s"])),
        "load_imbalance": float(busy_all.max() / busy_all.mean()),
        "workers_used": int(len(unique_pids)),
        "ray_median_s": ray_median,
        "ray_p90_s": float(np.percentile(dt[warm], 90)),
        "cold_ray_extra_s": float(np.median(dt[first_idx]) - ray_median),
        "rhs_eval_us": float(dt[ok].sum() / run["nfev"][ok].sum() * 1e6)
        if ok.any()
        else float("nan"),
        "n_dropped": int(np.isnan(run["nfev"]).sum()),
    }


# ---------------------------------------------------------------------------
# Sweeps
# ---------------------------------------------------------------------------


def _median_iqr(values):
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return float(med), float(q3 - q1)


def _aggregate(summaries):
    """Median (and IQR for wall time) across repeats of the same configuration."""
    agg = {"n_processes": summaries[0]["n_processes"], "n_rays": summaries[0]["n_rays"]}
    agg["wall_s"], agg["wall_iqr_s"] = _median_iqr([s["wall_s"] for s in summaries])
    for key in summaries[0]:
        if key not in agg:
            agg[key] = float(np.median([s[key] for s in summaries]))
    agg["workers_used"] = int(agg["workers_used"])
    agg["n_dropped"] = int(agg["n_dropped"])
    agg["repeats"] = len(summaries)
    return agg


def run_strong_scaling(environment, cfg, n_rays, log=print):
    """
    Fixed fan size at every CPU count.

    ``speedup = T_serial / T_p`` and ``efficiency = speedup / p``.

    Returns
    -------
    rows : list of dict
        one aggregated row for the serial baseline, then one per CPU count
    timeline : dict
        raw per-task arrays for the largest CPU count (first repeat), for plotting
    ray_times : dict
        per-ray wall times for the serial baseline and the largest CPU count
    """
    counts = (SERIAL,) + cfg.cpus
    runs = {p: [] for p in counts}
    for rep in range(cfg.repeats):
        for p in counts:
            label = "serial" if p == SERIAL else f"{p} CPU"
            log(f"    strong  rep {rep + 1}/{cfg.repeats}  {label:>8}  {n_rays} rays")
            runs[p].append(run_fan(environment, n_rays, p, cfg))

    rows = [_aggregate([summarize_run(r) for r in runs[p]]) for p in counts]
    t_serial = rows[0]["wall_s"]
    for row in rows:
        p = max(row["n_processes"], 1)
        row["speedup"] = t_serial / row["wall_s"]
        row["efficiency"] = row["speedup"] / p

    p_max = cfg.cpus[-1]
    timeline = {k: runs[p_max][0][k] for k in ("t0", "t1", "pid", "wall_s")}
    ray_times = {
        "serial": np.concatenate([r["t1"] - r["t0"] for r in runs[SERIAL]]),
        str(p_max): np.concatenate([r["t1"] - r["t0"] for r in runs[p_max]]),
    }
    return rows, timeline, ray_times


def run_weak_scaling(environment, cfg, log=print):
    """
    Fixed rays per CPU, ``n_rays = weak_rays_per_cpu * p``.

    ``efficiency = T_serial(weak_rays_per_cpu rays) / T_p``.
    """
    r = cfg.weak_rays_per_cpu
    counts = (SERIAL,) + cfg.cpus
    runs = {p: [] for p in counts}
    for rep in range(cfg.repeats):
        for p in counts:
            n = r * max(p, 1)
            label = "serial" if p == SERIAL else f"{p} CPU"
            log(f"    weak    rep {rep + 1}/{cfg.repeats}  {label:>8}  {n} rays")
            runs[p].append(run_fan(environment, n, p, cfg))

    rows = [_aggregate([summarize_run(run) for run in runs[p]]) for p in counts]
    t_serial = rows[0]["wall_s"]
    for row in rows:
        row["efficiency"] = t_serial / row["wall_s"]
    return rows


@contextlib.contextmanager
def _silence_output():
    """Redirect fds 1 and 2 to /dev/null, including for spawned worker processes.

    Silences progress bars and per-ray failure prints from the public API
    (tqdm reads ``TQDM_DISABLE`` at import time, too late to set it here).
    Exceptions still propagate.
    """
    import sys

    sys.stdout.flush()
    sys.stderr.flush()
    saved = {fd: os.dup(fd) for fd in (1, 2)}
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        for fd in saved:
            os.dup2(devnull, fd)
        yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        for fd, saved_fd in saved.items():
            os.dup2(saved_fd, fd)
            os.close(saved_fd)
        os.close(devnull)


def run_end_to_end(environment, n_processes, cfg):
    """
    Public-API pipeline: :func:`shoot_rays` fan -> :func:`find_eigenrays`.

    Pool startup is included in the stage timings, as users pay it.
    ``eigen_pools`` is the number of process pools :func:`find_eigenrays` spawns
    (at most one per call, when the total bracket count over all receiver depths
    exceeds its parallel threshold).
    """
    angles = np.linspace(-cfg.max_angle, cfg.max_angle, cfg.e2e_rays)
    with _silence_output():
        t0 = time.perf_counter()
        fan = pr.shoot_rays(
            cfg.source_depth,
            0.0,
            angles,
            cfg.receiver_range,
            cfg.num_range_save,
            environment,
            n_processes=n_processes,
            debug=False,
        )
        t1 = time.perf_counter()
        erays = pr.find_eigenrays(
            fan,
            cfg.e2e_receiver_depths,
            cfg.source_depth,
            0.0,
            cfg.receiver_range,
            cfg.num_range_save,
            environment,
            num_workers=n_processes,
            debug=False,
        )
        t2 = time.perf_counter()

    n_brackets = [
        int(np.count_nonzero(np.diff(np.sign(fan.zs[:, -1] + rd))))
        for rd in cfg.e2e_receiver_depths
    ]
    return {
        "n_processes": n_processes,
        "fan_s": t1 - t0,
        "eigen_s": t2 - t1,
        "total_s": t2 - t0,
        "fan_rays": len(fan),
        "brackets": int(sum(n_brackets)),
        "eigenrays_found": int(sum(erays.num_eigenrays_found.values())),
        "eigen_pools": int(
            sum(n_brackets) > _PARALLEL_THRESHOLD and n_processes != 1
        ),
    }


def _load_average():
    """1-minute system load average, or None where unsupported."""
    try:
        return os.getloadavg()[0]
    except (AttributeError, OSError):
        return None


BUSY_LOAD_FRACTION = 0.1


def _warn_if_busy(load, log):
    """Warn when other work is running: it silently corrupts scaling results."""
    n = available_cpus()
    if load is not None and load > BUSY_LOAD_FRACTION * n:
        log(
            f"    WARNING: system load average is {load:.1f} on {n} CPUs before "
            "timing; other processes will distort scaling results"
        )


def _warm_up(environment, cfg):
    """Load (or compile and cache) the numba kernels before any timing, so
    spawned workers find a populated cache instead of racing to compile."""
    pr.shoot_ray(
        cfg.source_depth,
        0.0,
        5.0,
        cfg.receiver_range,
        cfg.num_range_save,
        environment,
        debug=False,
    )


def run_benchmark(cfg, log=print):
    """
    Run the full benchmark.

    Returns
    -------
    results : dict
        JSON-serializable (after :func:`pygenray.benchmark.report.to_jsonable`)
        results keyed by tier, plus the configuration.
    """
    os.environ["TQDM_DISABLE"] = "1"  # for spawned workers, which import tqdm fresh
    results = {"config": cfg.to_dict(), "tiers": {}}
    t_bench = time.perf_counter()

    for tier in cfg.tiers:
        log(f"[{tier}] building environment")
        environment = build_environment(tier)
        _warm_up(environment, cfg)

        tier_results = {"load_before": _load_average()}
        _warn_if_busy(tier_results["load_before"], log)
        n_strong = cfg.strong_rays[tier]
        log(f"[{tier}] strong scaling ({n_strong} rays)")
        rows, timeline, ray_times = run_strong_scaling(environment, cfg, n_strong, log)
        tier_results["strong"] = rows
        tier_results["timeline"] = timeline
        tier_results["ray_times"] = ray_times

        log(f"[{tier}] weak scaling ({cfg.weak_rays_per_cpu} rays / CPU)")
        tier_results["weak"] = run_weak_scaling(environment, cfg, log)

        log(f"[{tier}] end-to-end ({cfg.e2e_rays}-ray fan -> eigenrays)")
        e2e = {p: [] for p in cfg.e2e_cpus}
        for rep in range(cfg.repeats):
            for p in cfg.e2e_cpus:
                log(f"    e2e     rep {rep + 1}/{cfg.repeats}  {p:>4} CPU")
                e2e[p].append(run_end_to_end(environment, p, cfg))
        tier_results["end_to_end"] = [
            {
                **runs[0],
                **{k: float(np.median([r[k] for r in runs])) for k in ("fan_s", "eigen_s", "total_s")},
                "total_iqr_s": _median_iqr([r["total_s"] for r in runs])[1],
                "repeats": len(runs),
            }
            for runs in e2e.values()
        ]
        tier_results["load_after"] = _load_average()
        results["tiers"][tier] = tier_results

    results["elapsed_s"] = time.perf_counter() - t_bench
    return results
