"""
Method-independent result containers, and saving / loading them as ``.npz``.

Every method's output is reduced to the same two things:

- :class:`FanEndpoints`: the state of every launch angle of the scenario fan at the
  receiver range (NaN / -1 where the method dropped the ray).
- :class:`ArrivalSet`: the arrivals, as flat arrays with a receiver depth index.

All values use the stored ``pr.RayFan`` / ``pr.Arrivals`` convention: launch angles
positive toward the surface, z and p negative down.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields

import numpy as np


@dataclass
class FanEndpoints:
    thetas: np.ndarray  # (N,) launch angles of the scenario fan, degrees
    ok: np.ndarray  # (N,) bool, the method returned this ray
    ts: np.ndarray  # (N,) travel time at the receiver range, s
    zs: np.ndarray  # (N,) depth at the receiver range, m (negative down)
    ps: np.ndarray  # (N,) ray parameter at the receiver range, s/m (negative down)
    n_botts: np.ndarray  # (N,) int, -1 if not ok
    n_surfs: np.ndarray  # (N,) int, -1 if not ok


@dataclass
class ArrivalSet:
    receiver_depths: np.ndarray  # (D,) positive, m
    num_brackets: np.ndarray  # (D,) int, eigenray brackets found in the fan
    num_found: np.ndarray  # (D,) int, eigenrays found
    depth_idx: np.ndarray  # (A,) int, index into receiver_depths
    launch_angles: np.ndarray  # (A,) degrees
    ts: np.ndarray  # (A,) arrival time corrected onto the receiver depth, s
    t_raw: np.ndarray  # (A,) traced end time, s
    z_raw: np.ndarray  # (A,) traced end depth, m (negative down)
    ps: np.ndarray  # (A,) ray parameter at the traced end, s/m (negative down)
    received_angles: np.ndarray  # (A,) degrees, NaN if the method does not provide it
    n_botts: np.ndarray  # (A,) int
    n_surfs: np.ndarray  # (A,) int

    @property
    def miss(self) -> np.ndarray:
        """Depth miss of each traced eigenray end point from its receiver depth (m)."""
        return np.abs(self.z_raw + self.receiver_depths[self.depth_idx])


@dataclass
class MethodResult:
    """One method's output on one scenario."""

    method: str
    scenario: str
    fan: FanEndpoints
    arrivals: ArrivalSet
    settings: dict = field(default_factory=dict)  # solver settings used
    elapsed: float = float("nan")  # wall time, s

    def to_arrays(self, prefix: str) -> dict:
        out = {
            f"{prefix}fan__{f.name}": getattr(self.fan, f.name)
            for f in fields(FanEndpoints)
        }
        out.update(
            {
                f"{prefix}arr__{f.name}": getattr(self.arrivals, f.name)
                for f in fields(ArrivalSet)
            }
        )
        meta = {
            "method": self.method,
            "scenario": self.scenario,
            "settings": self.settings,
            "elapsed": self.elapsed,
        }
        out[f"{prefix}meta"] = np.array(json.dumps(meta, default=_json_default))
        return out

    @classmethod
    def from_arrays(cls, data, prefix: str) -> MethodResult:
        fan = FanEndpoints(
            **{
                f.name: np.asarray(data[f"{prefix}fan__{f.name}"])
                for f in fields(FanEndpoints)
            }
        )
        arr = ArrivalSet(
            **{
                f.name: np.asarray(data[f"{prefix}arr__{f.name}"])
                for f in fields(ArrivalSet)
            }
        )
        meta = json.loads(str(data[f"{prefix}meta"]))
        return cls(
            meta["method"],
            meta["scenario"],
            fan,
            arr,
            meta["settings"],
            meta["elapsed"],
        )


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, tuple):
        return list(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def save_results(path, results: dict, metadata: dict | None = None):
    """Save ``{key: MethodResult}`` and free-form metadata to one ``.npz`` file."""
    arrays = {}
    for key, res in results.items():
        arrays.update(res.to_arrays(f"{key}__"))
    arrays["__keys__"] = np.array(json.dumps(list(results)))
    arrays["__metadata__"] = np.array(json.dumps(metadata or {}, default=_json_default))
    np.savez_compressed(path, **arrays)


def load_results(path):
    """Inverse of :func:`save_results`: returns ``({key: MethodResult}, metadata)``."""
    with np.load(path, allow_pickle=False) as data:
        keys = json.loads(str(data["__keys__"]))
        metadata = json.loads(str(data["__metadata__"]))
        results = {k: MethodResult.from_arrays(data, f"{k}__") for k in keys}
    return results, metadata


__all__ = ["ArrivalSet", "FanEndpoints", "MethodResult", "load_results", "save_results"]
