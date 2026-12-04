"""
Multiprocessing and end-to-end performance benchmark, run with ``pygenray --benchmark``.

See :mod:`pygenray.benchmark.runner` for what is measured and
:mod:`pygenray.benchmark.environments` for the environment tiers.
"""

from pygenray.benchmark.runner import BenchmarkConfig, run_benchmark

__all__ = ["BenchmarkConfig", "run_benchmark"]
