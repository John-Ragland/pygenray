"""
Compare two methods' results, ray by ray and arrival by arrival.

**Fans** are compared at identical launch angles. Rays whose bounce counts differ
follow different paths, so their end-point differences are not meaningful: they are
counted (``bounce_mismatch``) and left out of the difference statistics.

**Arrivals** are matched within each receiver depth: a pair must have the same bounce
counts (ray ID) and launch angles within ``max_dtheta``. Matching is one-to-one, closest
launch angles first. Arrivals of the reference with no partner are ``missing``, those of
the candidate with no partner are ``extra``.

**Accuracy relative to numba** (:func:`~pygenray.validation.compare.assess`): numba's own error is estimated as its
distance from ``numba-tight`` (much tighter tolerances and ztol). A candidate's accuracy
ratio for a quantity is::

    ratio = p99 |candidate - numba-tight| / p99 |numba - numba-tight|

A ratio of 1 means the candidate is as accurate as numba; below 1, more accurate.
Comparing a candidate directly against ``numba`` mixes the errors of both, so that
comparison is reported too but not used for the ratio.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .results import ArrivalSet, FanEndpoints, MethodResult

#: Fan quantities compared, as name -> (attribute, unit)
FAN_QUANTITIES = {"t": ("ts", "s"), "z": ("zs", "m"), "p": ("ps", "s/m")}
#: Arrival quantities compared, as name -> (attribute, unit)
ARRIVAL_QUANTITIES = {
    "t": ("ts", "s"),
    "launch_angle": ("launch_angles", "deg"),
    "p": ("ps", "s/m"),
    "received_angle": ("received_angles", "deg"),
}


@dataclass
class Stats:
    """Distribution of absolute differences."""

    n: int
    median: float
    p99: float
    max: float

    @classmethod
    def of(cls, d) -> Stats:
        d = np.abs(np.asarray(d, dtype=float))
        d = d[np.isfinite(d)]
        if d.size == 0:
            return cls(0, np.nan, np.nan, np.nan)
        return cls(
            int(d.size),
            float(np.median(d)),
            float(np.percentile(d, 99)),
            float(d.max()),
        )


@dataclass
class FanComparison:
    n_rays: int
    n_both_ok: int
    only_ref_ok: np.ndarray  # launch angles traced only by the reference
    only_cand_ok: np.ndarray  # launch angles traced only by the candidate
    bounce_mismatch: (
        np.ndarray
    )  # launch angles where both traced but bounce counts differ
    stats: dict  # quantity -> Stats, over rays with equal bounce counts
    worst: list = field(default_factory=list)  # [(theta, dt, dz)] largest |dt| first


@dataclass
class ArrivalComparison:
    n_ref: int
    n_cand: int
    pairs: np.ndarray  # (M, 2) int, (ref index, cand index)
    missing: np.ndarray  # ref indices with no match
    extra: np.ndarray  # cand indices with no match
    stats: dict  # quantity -> Stats over matched pairs
    worst: list = field(default_factory=list)  # [(depth, launch angle, nb, ns, dt)]


def compare_fans(
    ref: FanEndpoints, cand: FanEndpoints, n_worst: int = 5
) -> FanComparison:
    """Compare two fans traced at the same launch angles (see module docstring)."""
    if ref.thetas.shape != cand.thetas.shape or not np.array_equal(
        ref.thetas, cand.thetas
    ):
        raise ValueError("fans must be traced at identical launch angles")
    both = ref.ok & cand.ok
    same_id = both & (ref.n_botts == cand.n_botts) & (ref.n_surfs == cand.n_surfs)
    stats = {
        q: Stats.of(getattr(cand, a)[same_id] - getattr(ref, a)[same_id])
        for q, (a, _) in FAN_QUANTITIES.items()
    }
    dt = np.abs(cand.ts - ref.ts)
    idx = np.flatnonzero(same_id)
    order = idx[np.argsort(dt[idx])[::-1][:n_worst]]
    worst = [
        (
            float(ref.thetas[i]),
            float(cand.ts[i] - ref.ts[i]),
            float(cand.zs[i] - ref.zs[i]),
        )
        for i in order
    ]
    return FanComparison(
        n_rays=int(ref.thetas.size),
        n_both_ok=int(both.sum()),
        only_ref_ok=ref.thetas[ref.ok & ~cand.ok],
        only_cand_ok=ref.thetas[cand.ok & ~ref.ok],
        bounce_mismatch=ref.thetas[both & ~same_id],
        stats=stats,
        worst=worst,
    )


def match_arrivals(ref: ArrivalSet, cand: ArrivalSet, max_dtheta: float) -> np.ndarray:
    """One-to-one pairs (ref index, cand index): same receiver depth, same bounce
    counts, launch angles within ``max_dtheta``; closest launch angles first."""
    if not np.array_equal(ref.receiver_depths, cand.receiver_depths):
        raise ValueError("arrival sets must use the same receiver depths")
    ri, ci = np.meshgrid(np.arange(ref.ts.size), np.arange(cand.ts.size), indexing="ij")
    ri, ci = ri.ravel(), ci.ravel()
    ok = (
        (ref.depth_idx[ri] == cand.depth_idx[ci])
        & (ref.n_botts[ri] == cand.n_botts[ci])
        & (ref.n_surfs[ri] == cand.n_surfs[ci])
    )
    dth = np.abs(ref.launch_angles[ri] - cand.launch_angles[ci])
    ok &= dth <= max_dtheta
    ri, ci, dth = ri[ok], ci[ok], dth[ok]
    used_r, used_c, pairs = set(), set(), []
    for k in np.argsort(dth, kind="stable"):
        if ri[k] in used_r or ci[k] in used_c:
            continue
        used_r.add(ri[k])
        used_c.add(ci[k])
        pairs.append((ri[k], ci[k]))
    pairs = np.array(sorted(pairs), dtype=int).reshape(-1, 2)
    return pairs


def compare_arrivals(
    ref: ArrivalSet, cand: ArrivalSet, max_dtheta: float, n_worst: int = 5
) -> ArrivalComparison:
    """Match arrivals (see :func:`match_arrivals`) and summarise the differences of matched pairs."""
    pairs = match_arrivals(ref, cand, max_dtheta)
    r, c = pairs[:, 0], pairs[:, 1]
    stats = {
        q: Stats.of(getattr(cand, a)[c] - getattr(ref, a)[r])
        for q, (a, _) in ARRIVAL_QUANTITIES.items()
    }
    dt = cand.ts[c] - ref.ts[r]
    order = np.argsort(np.abs(dt))[::-1][:n_worst]
    worst = [
        (
            float(ref.receiver_depths[ref.depth_idx[r[k]]]),
            float(ref.launch_angles[r[k]]),
            int(ref.n_botts[r[k]]),
            int(ref.n_surfs[r[k]]),
            float(dt[k]),
        )
        for k in order
    ]
    return ArrivalComparison(
        n_ref=int(ref.ts.size),
        n_cand=int(cand.ts.size),
        pairs=pairs,
        missing=np.setdiff1d(np.arange(ref.ts.size), r),
        extra=np.setdiff1d(np.arange(cand.ts.size), c),
        stats=stats,
        worst=worst,
    )


@dataclass
class Comparison:
    """A candidate against one reference (fan and arrivals)."""

    fan: FanComparison
    arrivals: ArrivalComparison


def compare(ref: MethodResult, cand: MethodResult, max_dtheta: float) -> Comparison:
    """Compare a candidate with a reference: fan end points and arrivals."""
    return Comparison(
        compare_fans(ref.fan, cand.fan),
        compare_arrivals(ref.arrivals, cand.arrivals, max_dtheta),
    )


@dataclass
class Assessment:
    """A candidate on one scenario, judged against numba and numba-tight."""

    scenario: str
    candidate: str
    vs_numba: Comparison  # direct difference from numba
    vs_truth: Comparison  # candidate vs numba-tight
    floor: Comparison  # numba vs numba-tight: numba's own error
    fan_ratio: dict  # quantity -> p99 ratio (candidate error / numba error)
    arrival_ratio: dict  # quantity -> p99 ratio
    miss: dict  # role ("candidate", "numba", "numba-tight") -> Stats of end-point depth miss (m)
    elapsed: dict  # role -> wall time (s)


def _ratio(num: Stats, den: Stats) -> float:
    if num.n == 0 or den.n == 0:
        return np.nan
    if den.p99 == 0:
        return 0.0 if num.p99 == 0 else np.inf
    return num.p99 / den.p99


def assess(
    numba: MethodResult, tight: MethodResult, cand: MethodResult, max_dtheta: float
) -> Assessment:
    """Judge ``cand`` against ``numba`` and ``numba-tight``: differences, numba's own error, and accuracy ratios."""
    vs_numba = compare(numba, cand, max_dtheta)
    vs_truth = compare(tight, cand, max_dtheta)
    floor = compare(tight, numba, max_dtheta)
    return Assessment(
        scenario=numba.scenario,
        candidate=cand.method,
        vs_numba=vs_numba,
        vs_truth=vs_truth,
        floor=floor,
        fan_ratio={
            q: _ratio(vs_truth.fan.stats[q], floor.fan.stats[q]) for q in FAN_QUANTITIES
        },
        arrival_ratio={
            q: _ratio(vs_truth.arrivals.stats[q], floor.arrivals.stats[q])
            for q in ARRIVAL_QUANTITIES
        },
        miss={r: Stats.of(m.arrivals.miss) for r, m in _roles(numba, tight, cand)},
        elapsed={r: m.elapsed for r, m in _roles(numba, tight, cand)},
    )


def _roles(numba, tight, cand):
    return (("candidate", cand), ("numba", numba), ("numba-tight", tight))


@dataclass(frozen=True)
class Acceptance:
    """
    Pass/fail rule for a candidate on one scenario. The candidate passes when

    - its p99 error is at most ``max_ratio`` times numba's (fan t and z, arrival t);
    - against numba-tight, it has at most ``slack`` more missing arrivals, fan rays with
      different bounce counts, and dropped fan rays than numba has, where
      ``slack = max(min_slack, slack_fraction * count)``.

    Extra arrivals are reported but never fail: a method may find eigenrays that
    numba misses.
    """

    max_ratio: float = 3.0
    min_slack: int = 2
    slack_fraction: float = 0.05

    def check(self, a: Assessment) -> list[str]:
        failures = []
        ratios = {f"fan {q}": a.fan_ratio[q] for q in ("t", "z")}
        ratios["arrival t"] = a.arrival_ratio["t"]
        for name, r in ratios.items():
            if np.isfinite(r) and r > self.max_ratio or np.isinf(r):
                failures.append(
                    f"{name} error {r:.3g}x numba's (limit {self.max_ratio:g}x)"
                )

        def allow(n):
            return max(self.min_slack, int(np.ceil(self.slack_fraction * n)))

        counts = {
            "missing arrivals": (
                len(a.vs_truth.arrivals.missing),
                len(a.floor.arrivals.missing),
                a.floor.arrivals.n_ref,
            ),
            "fan bounce mismatches": (
                len(a.vs_truth.fan.bounce_mismatch),
                len(a.floor.fan.bounce_mismatch),
                a.floor.fan.n_rays,
            ),
            "dropped fan rays": (
                len(a.vs_truth.fan.only_ref_ok),
                len(a.floor.fan.only_ref_ok),
                a.floor.fan.n_rays,
            ),
        }
        for name, (cand_n, numba_n, total) in counts.items():
            if cand_n > numba_n + allow(total):
                failures.append(
                    f"{name}: {cand_n} vs numba's {numba_n} (allowed +{allow(total)})"
                )
        return failures


DEFAULT_ACCEPTANCE = Acceptance()
