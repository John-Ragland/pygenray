"""
Benchmark reporting: host metadata, JSON output, terminal tables and figures.
"""

import datetime
import json
import os
import pathlib
import platform
import subprocess
import sys

import numpy as np

from pygenray.benchmark.environments import TIER_DESCRIPTIONS
from pygenray.benchmark.runner import SERIAL, available_cpus

# categorical slots 1-3 of the reference palette (validated for all-pairs use)
TIER_COLORS = {"const": "#2a78d6", "munk": "#eb6834", "gm": "#1baf7a"}
SERIES_COLORS = ("#2a78d6", "#eb6834")
INK = "#0b0b0b"
INK_SECONDARY = "#52514e"
GRID = "#e4e3df"


# ---------------------------------------------------------------------------
# Host metadata
# ---------------------------------------------------------------------------


def _cpu_topology():
    """CPU model and physical core count from /proc/cpuinfo (Linux only)."""
    model, cores = platform.processor() or None, None
    try:
        text = pathlib.Path("/proc/cpuinfo").read_text()
    except OSError:
        return model, cores
    physical = set()
    phys_id = core_id = None
    for line in text.splitlines():
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        if key == "model name":
            model = value
        elif key == "physical id":
            phys_id = value
        elif key == "core id":
            core_id = value
        elif not line.strip() and core_id is not None:
            physical.add((phys_id, core_id))
            phys_id = core_id = None
    if core_id is not None:
        physical.add((phys_id, core_id))
    return model, (len(physical) or None)


def _git_commit():
    src = pathlib.Path(__file__).resolve().parent
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=src,
            capture_output=True,
            text=True,
            timeout=5,
        )
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=src,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip() + ("-dirty" if dirty.stdout.strip() else "")


def host_info():
    """Metadata needed to compare benchmark results across machines and commits."""
    import numba
    import scipy

    try:
        from pygenray.__about__ import __version__
    except ImportError:
        __version__ = None

    model, physical = _cpu_topology()
    return {
        "timestamp": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "platform": platform.platform(),
        "cpu_model": model,
        "logical_cpus": os.cpu_count(),
        "physical_cores": physical,
        "available_cpus": available_cpus(),
        "python": sys.version.split()[0],
        "pygenray": __version__,
        "git_commit": _git_commit(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "numba": numba.__version__,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }


# ---------------------------------------------------------------------------
# JSON
# ---------------------------------------------------------------------------


def to_jsonable(obj):
    """Recursively convert numpy types / arrays to plain Python for JSON."""
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return to_jsonable(obj.tolist())
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        obj = float(obj)
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


def write_json(results, path):
    path = pathlib.Path(path)
    path.write_text(json.dumps(to_jsonable(results), indent=1))
    return path


# ---------------------------------------------------------------------------
# Terminal tables
# ---------------------------------------------------------------------------


def _cpu_label(n_processes):
    return "serial" if n_processes == SERIAL else str(n_processes)


def _table(headers, rows):
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    lines = ["  ".join(h.rjust(w) for h, w in zip(headers, widths))]
    lines.append("  ".join("-" * w for w in widths))
    lines += ["  ".join(c.rjust(w) for c, w in zip(r, widths)) for r in rows]
    return "\n".join("  " + line for line in lines)


def format_report(results):
    """Human-readable summary of a benchmark run."""
    host = results["host"]
    cfg = results["config"]
    out = [
        "",
        "pygenray benchmark",
        "==================",
        f"host     {host['hostname']}  |  {host['cpu_model']}",
        f"cpus     {host['available_cpus']} available, "
        f"{host['physical_cores']} physical cores",
        f"version  pygenray {host['pygenray']}  ({host['git_commit']})",
        f"mode     {cfg['mode']}, {cfg['repeats']} repeat(s), median wall times; "
        f"elapsed {results['elapsed_s'] / 60:.1f} min",
    ]

    for tier, res in results["tiers"].items():
        out += ["", f"[{tier}] {TIER_DESCRIPTIONS[tier]}"]
        load = res.get("load_before")
        if load is not None and load > 0.1 * host["available_cpus"]:
            out.append(
                f"  WARNING: load average {load:.1f} before timing; results may be distorted"
            )

        strong = res["strong"]
        out += ["", f"  strong scaling: {strong[0]['n_rays']} rays"]
        out.append(
            _table(
                ["CPUs", "wall s", "±IQR", "speedup", "effic", "util", "imbal",
                 "ramp s", "ray ms", "µs/RHS"],
                [
                    [
                        _cpu_label(r["n_processes"]),
                        f"{r['wall_s']:.2f}",
                        f"{r['wall_iqr_s']:.2f}",
                        f"{r['speedup']:.2f}",
                        f"{r['efficiency']:.2f}",
                        f"{r['utilization']:.2f}",
                        f"{r['load_imbalance']:.2f}",
                        f"{r['ramp_s']:.2f}",
                        f"{r['ray_median_s'] * 1e3:.1f}",
                        f"{r['rhs_eval_us']:.1f}",
                    ]
                    for r in strong
                ],
            )
        )
        serial, pool1 = strong[0], next((r for r in strong if r["n_processes"] == 1), None)
        if pool1 is not None:
            out.append(
                f"  Pool(1) overhead vs serial: {pool1['wall_s'] - serial['wall_s']:+.2f} s "
                f"({pool1['wall_s'] / serial['wall_s'] - 1:+.0%})"
            )

        weak = res["weak"]
        out += ["", f"  weak scaling: {cfg['weak_rays_per_cpu']} rays / CPU"]
        out.append(
            _table(
                ["CPUs", "rays", "wall s", "±IQR", "effic", "ramp s", "ray ms"],
                [
                    [
                        _cpu_label(r["n_processes"]),
                        str(r["n_rays"]),
                        f"{r['wall_s']:.2f}",
                        f"{r['wall_iqr_s']:.2f}",
                        f"{r['efficiency']:.2f}",
                        f"{r['ramp_s']:.2f}",
                        f"{r['ray_median_s'] * 1e3:.1f}",
                    ]
                    for r in weak
                ],
            )
        )

        e2e = res["end_to_end"]
        out += [
            "",
            f"  end-to-end: {cfg['e2e_rays']}-ray fan -> eigenrays at "
            f"{len(cfg['e2e_receiver_depths'])} receiver depths",
        ]
        out.append(
            _table(
                ["CPUs", "fan s", "eigen s", "total s", "±IQR", "found/brackets",
                 "eigen pools"],
                [
                    [
                        str(r["n_processes"]),
                        f"{r['fan_s']:.2f}",
                        f"{r['eigen_s']:.2f}",
                        f"{r['total_s']:.2f}",
                        f"{r['total_iqr_s']:.2f}",
                        f"{r['eigenrays_found']}/{r['brackets']}",
                        str(r["eigen_pools"]),
                    ]
                    for r in e2e
                ],
            )
        )
        if len(e2e) > 1:
            out.append(f"  end-to-end speedup: {e2e[0]['total_s'] / e2e[-1]['total_s']:.2f}x")

    out += [
        "",
        "columns: effic = speedup / CPUs (strong) or T_serial / T_p (weak); "
        "util = ray time / (CPUs x wall);",
        "  imbal = max / mean worker busy time; ramp = time until every worker "
        "has started a ray;",
        "  ray ms = median warm per-ray time; µs/RHS = ray time per ODE "
        "right-hand-side evaluation",
        "",
    ]
    return "\n".join(out)


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def _style(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK_SECONDARY)
    ax.tick_params(colors=INK_SECONDARY, labelsize=9)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.title.set_color(INK)


def _cpu_axis(ax, cpus, physical_cores):
    ax.set_xscale("log", base=2)
    ax.set_xticks(cpus)
    ax.set_xticklabels([str(p) for p in cpus])
    ax.minorticks_off()
    ax.set_xlabel("CPUs")
    if physical_cores and physical_cores < max(cpus):
        ax.axvline(physical_cores, color=INK_SECONDARY, lw=1, ls=":")
        ax.annotate(
            "physical cores",
            (physical_cores, 1),
            xycoords=("data", "axes fraction"),
            xytext=(-4, -4),
            textcoords="offset points",
            ha="right",
            va="top",
            fontsize=8,
            color=INK_SECONDARY,
        )


def plot_scaling(results, path):
    import matplotlib.ticker
    import matplotlib.pyplot as plt

    cpus = results["config"]["cpus"]
    physical = results["host"]["physical_cores"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), constrained_layout=True)
    (ax_sp, ax_eff), (ax_weak, ax_ray) = axes

    ax_sp.plot(cpus, cpus, color=INK_SECONDARY, lw=1, ls="--", label="ideal")
    for ax in (ax_eff, ax_weak):
        ax.axhline(1.0, color=INK_SECONDARY, lw=1, ls="--")

    for tier, res in results["tiers"].items():
        color = TIER_COLORS[tier]
        style = dict(color=color, lw=2, marker="o", ms=6, label=tier)
        strong = [r for r in res["strong"] if r["n_processes"] != SERIAL]
        p = [r["n_processes"] for r in strong]
        ax_sp.plot(p, [r["speedup"] for r in strong], **style)
        ax_eff.plot(p, [r["efficiency"] for r in strong], **style)
        weak = [r for r in res["weak"] if r["n_processes"] != SERIAL]
        ax_weak.plot([r["n_processes"] for r in weak], [r["efficiency"] for r in weak], **style)
        serial = res["strong"][0]["rhs_eval_us"]
        ax_ray.plot(p, [r["rhs_eval_us"] for r in strong], **style)
        ax_ray.axhline(serial, color=color, lw=1, ls=":")

    ax_sp.set(title="Strong scaling: speedup vs serial", ylabel="speedup")
    ax_sp.set_yscale("log", base=2)
    ax_sp.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax_eff.set(title="Strong scaling: parallel efficiency", ylabel="speedup / CPUs")
    ax_weak.set(title="Weak scaling: efficiency", ylabel="T_serial / T_p")
    ax_ray.set(
        title="Per-ray cost per CPU (dotted: serial)",
        ylabel="µs per RHS evaluation",
    )
    for ax in (ax_eff, ax_weak):
        ax.set_ylim(0, 1.1)
    ax_ray.set_ylim(bottom=0)
    for ax in axes.flat:
        _style(ax)
        _cpu_axis(ax, cpus, physical)
    ax_sp.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_timelines(results, path):
    """Worker Gantt chart at the largest CPU count, one panel per tier."""
    import matplotlib.ticker
    import matplotlib.pyplot as plt

    tiers = list(results["tiers"])
    p_max = results["config"]["cpus"][-1]
    fig, axes = plt.subplots(
        len(tiers), 1, figsize=(11, 2.5 + 2.2 * len(tiers)), squeeze=False,
        constrained_layout=True,
    )
    for ax, tier in zip(axes[:, 0], tiers):
        tl = results["tiers"][tier]["timeline"]
        t0, t1, pids = (np.asarray(tl[k]) for k in ("t0", "t1", "pid"))
        order = {pid: i for i, pid in enumerate(sorted(set(pids.tolist()), key=lambda q: t0[pids == q].min()))}
        rows = np.array([order[q] for q in pids.tolist()])
        ax.axvspan(0, t0.min(), color=GRID, lw=0)
        ax.annotate("pool startup", (t0.min() / 2, 1), xycoords=("data", "axes fraction"),
                    xytext=(0, -4), textcoords="offset points", ha="center", va="top",
                    fontsize=8, color=INK_SECONDARY)
        ax.barh(rows, t1 - t0, left=t0, height=0.8, color=TIER_COLORS[tier], lw=0)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        ax.axvline(tl["wall_s"], color=INK_SECONDARY, lw=1, ls="--")
        ax.set(
            title=f"{tier}: worker timeline, {p_max} CPUs ({len(t0)} rays, "
            f"wall {tl['wall_s']:.1f} s; gaps = idle)",
            xlabel="seconds since shoot call",
            ylabel="worker (by start)",
        )
        ax.set_xlim(0, tl["wall_s"] * 1.02)
        ax.set_ylim(-0.5, max(len(order), 1) - 0.5)
        _style(ax)
        ax.grid(False, axis="y")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_ray_times(results, path):
    """Per-ray wall time distributions: serial vs largest CPU count."""
    import matplotlib.pyplot as plt

    tiers = list(results["tiers"])
    fig, axes = plt.subplots(
        1, len(tiers), figsize=(4 * len(tiers) + 1, 3.8), squeeze=False,
        constrained_layout=True,
    )
    for ax, tier in zip(axes[0], tiers):
        times = results["tiers"][tier]["ray_times"]
        all_ms = np.concatenate([np.asarray(v) for v in times.values()]) * 1e3
        bins = np.geomspace(max(all_ms.min(), 1e-3), all_ms.max(), 40)
        for color, (label, values) in zip(SERIES_COLORS, times.items()):
            name = "serial" if label == "serial" else f"{label} CPUs"
            ax.hist(np.asarray(values) * 1e3, bins=bins, color=color, alpha=0.6,
                    label=name, lw=0)
        ax.set_xscale("log")
        ax.set(title=f"{tier}: per-ray wall time", xlabel="ms per ray", ylabel="rays")
        _style(ax)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_end_to_end(results, path):
    """Stacked fan / eigenray stage times at each end-to-end CPU count."""
    import matplotlib.pyplot as plt

    labels, fan, eigen = [], [], []
    for tier, res in results["tiers"].items():
        for r in res["end_to_end"]:
            labels.append(f"{tier}  {r['n_processes']} CPU")
            fan.append(r["fan_s"])
            eigen.append(r["eigen_s"])
    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(9, 1.2 + 0.45 * len(labels)), constrained_layout=True)
    ax.barh(y, fan, color=SERIES_COLORS[0], height=0.7, label="ray fan")
    ax.barh(y, eigen, left=fan, color=SERIES_COLORS[1], height=0.7, label="eigenrays",
            edgecolor="white", lw=2)
    for yi, f, e in zip(y, fan, eigen):
        ax.annotate(f"{f + e:.1f} s", (f + e, yi), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=8, color=INK_SECONDARY)
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set(title="End-to-end: ray fan → eigenrays", xlabel="seconds (median)")
    ax.set_xlim(0, max(np.add(fan, eigen)) * 1.15)
    _style(ax)
    ax.grid(False, axis="y")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_all(results, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    out_dir = pathlib.Path(out_dir)
    return [
        plot_scaling(results, out_dir / "scaling.png"),
        plot_timelines(results, out_dir / "timelines.png"),
        plot_ray_times(results, out_dir / "ray_times.png"),
        plot_end_to_end(results, out_dir / "end_to_end.png"),
    ]
