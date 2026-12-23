"""
Validation report: a Markdown summary and per-scenario detail, plus JSON.
"""

from __future__ import annotations

import dataclasses
import json

import numpy as np

from .compare import (
    ARRIVAL_QUANTITIES,
    DEFAULT_ACCEPTANCE,
    FAN_QUANTITIES,
    Assessment,
    Stats,
)
from .scenarios import SCENARIOS


def _g(x, digits=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if isinstance(x, float) and np.isinf(x):
        return "∞"
    return f"{x:.{digits}g}"


def _stats(s: Stats):
    return "–" if s.n == 0 else f"{_g(s.median)} / {_g(s.p99)} / {_g(s.max)}"


def _ratio(r):
    return _g(r, 3)


def _angles(a, limit=8):
    a = np.asarray(a, dtype=float)
    txt = ", ".join(f"{v:.3f}" for v in a[:limit])
    return txt + (f", … (+{a.size - limit})" if a.size > limit else "")


def summary_table(assessments: list[Assessment]) -> str:
    lines = [
        (
            "| scenario | fan t ratio | fan z ratio | arrival t ratio "
            "| arrivals: candidate / numba / numba-tight | missing / extra vs numba "
            "| bounce mismatches: candidate / numba | time: candidate / numba | result |"
        ),
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for a in assessments:
        failures = DEFAULT_ACCEPTANCE.check(a)
        lines.append(
            f"| {a.scenario} | {_ratio(a.fan_ratio['t'])} | {_ratio(a.fan_ratio['z'])} "
            f"| {_ratio(a.arrival_ratio['t'])} "
            f"| {a.vs_numba.arrivals.n_cand} / {a.vs_numba.arrivals.n_ref} / {a.floor.arrivals.n_ref} "
            f"| {len(a.vs_numba.arrivals.missing)} / {len(a.vs_numba.arrivals.extra)} "
            f"| {len(a.vs_truth.fan.bounce_mismatch)} / {len(a.floor.fan.bounce_mismatch)} "
            f"| {_g(a.elapsed['candidate'], 3)} s / {_g(a.elapsed['numba'], 3)} s "
            f"| {'pass' if not failures else 'FAIL: ' + '; '.join(failures)} |"
        )
    return "\n".join(lines)


def _quantity_table(quantities, floor, truth, direct, ratios):
    lines = [
        (
            "| quantity | numba's error (numba vs tight) | candidate's error (candidate vs tight) "
            "| ratio (p99) | candidate vs numba |"
        ),
        "|---|---:|---:|---:|---:|",
    ]
    for q, (_, unit) in quantities.items():
        lines.append(
            f"| {q} ({unit}) | {_stats(floor[q])} | {_stats(truth[q])} | {_ratio(ratios[q])} | {_stats(direct[q])} |"
        )
    return "\n".join(lines)


def scenario_detail(a: Assessment) -> str:
    sc = SCENARIOS.get(a.scenario)
    out = [f"### {a.scenario}" + (f": {sc.description}" if sc else "")]
    out.append("")
    out.append(
        "Absolute differences, shown as median / p99 / max. The ratio is p99 of the candidate's error over p99 of numba's error."
    )
    out.append("")
    vf, tf, ff = a.vs_numba.fan, a.vs_truth.fan, a.floor.fan
    out.append(
        f"**Ray fan end points** ({ff.n_rays} launch angles; rays with different bounce counts excluded)"
    )
    out.append("")
    out.append(
        _quantity_table(FAN_QUANTITIES, ff.stats, tf.stats, vf.stats, a.fan_ratio)
    )
    out.append("")
    out.append(
        f"- Traced by numba only: {len(vf.only_ref_ok)} {_angles(vf.only_ref_ok)}"
    )
    out.append(
        f"- Traced by candidate only: {len(vf.only_cand_ok)} {_angles(vf.only_cand_ok)}"
    )
    out.append(
        f"- Bounce counts differ from numba-tight: candidate {len(tf.bounce_mismatch)}, numba {len(ff.bounce_mismatch)}. "
        f"From numba: {len(vf.bounce_mismatch)} {_angles(vf.bounce_mismatch)}"
    )
    if vf.worst and any(dt != 0 for _, dt, _ in vf.worst):
        worst = "; ".join(
            f"{th:.3f}° Δt {_g(dt)} s Δz {_g(dz)} m" for th, dt, dz in vf.worst[:3]
        )
        out.append(f"- Largest differences from numba: {worst}")
    out.append("")
    va, ta, fa = a.vs_numba.arrivals, a.vs_truth.arrivals, a.floor.arrivals
    out.append(
        f"**Arrivals** (numba {va.n_ref}, numba-tight {fa.n_ref}, candidate {va.n_cand}; "
        "matched by receiver depth, bounce counts and launch angle)"
    )
    out.append("")
    out.append(
        _quantity_table(
            ARRIVAL_QUANTITIES, fa.stats, ta.stats, va.stats, a.arrival_ratio
        )
    )
    out.append("")
    out.append(
        f"- Against numba: {len(va.pairs)} matched, {len(va.missing)} missing, {len(va.extra)} extra"
    )
    out.append(
        f"- Against numba-tight: candidate {len(ta.pairs)} matched, {len(ta.missing)} missing, {len(ta.extra)} extra; "
        f"numba {len(fa.pairs)} matched, {len(fa.missing)} missing, {len(fa.extra)} extra"
    )
    if va.worst and any(dt != 0 for *_, dt in va.worst):
        worst = "; ".join(
            f"z={d:.0f} m θ={th:.3f}° ({nb}b,{ns}s) Δt {_g(dt)} s"
            for d, th, nb, ns, dt in va.worst[:3]
        )
        out.append(f"- Largest arrival-time differences from numba: {worst}")
    miss = ", ".join(f"{m} {_g(s.median)} / {_g(s.max)} m" for m, s in a.miss.items())
    out.append(f"- Eigenray end-point miss from receiver depth (median / max): {miss}")
    return "\n".join(out)


def format_report(
    assessments: list[Assessment], method: str, reference_meta: dict | None = None
) -> str:
    out = [f"# pygenray validation: `{method}`", ""]
    out.append(
        "The ratio columns compare the candidate's error with numba's own error, where error means "
        "distance from `numba-tight` (much tighter tolerances and ztol). 1 means as accurate as numba, "
        "and below 1 means more accurate."
    )
    out.append("")
    if reference_meta:
        m = next(iter(reference_meta.values()))
        out.append(
            f"References: pygenray {m.get('pygenray')} ({m.get('git')}), generated {m.get('date')}, "
            f"numpy {m.get('numpy')}, scipy {m.get('scipy')}, numba {m.get('numba')}."
        )
        out.append("")
    out.append("## Summary")
    out.append("")
    acc = DEFAULT_ACCEPTANCE
    out.append(
        f"Pass rule: every error ratio ≤ {acc.max_ratio:g}, and against numba-tight no more than "
        f"max({acc.min_slack}, {acc.slack_fraction:.0%} of the total) more missing arrivals, fan bounce "
        "mismatches or dropped fan rays than numba has. Extra arrivals never fail."
    )
    out.append("")
    out.append(summary_table(assessments))
    out.append("")
    out.append("## Scenarios")
    for a in assessments:
        out.append("")
        out.append(scenario_detail(a))
    return "\n".join(out) + "\n"


def _to_jsonable(o):
    if dataclasses.is_dataclass(o):
        return {k: _to_jsonable(v) for k, v in dataclasses.asdict(o).items()}
    if isinstance(o, dict):
        return {str(k): _to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_to_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def write_json(assessments: list[Assessment], path, extra: dict | None = None):
    payload = {"assessments": [_to_jsonable(a) for a in assessments], **(extra or {})}
    with open(path, "w") as f:
        json.dump(payload, f, indent=1, default=lambda o: None)
    return path
