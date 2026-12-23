"""
Validation suite: quantify how a method's results differ from the numba path.

Run with ``pygenray --validate [--method NAME]``. See ``docs/validation.md`` for the
method. Modules:

- :mod:`~pygenray.validation.scenarios`: the fixed problems every method is run on
- :mod:`~pygenray.validation.methods`: methods under validation (``numba``,
  ``numba-tight``; others register themselves)
- :mod:`~pygenray.validation.results`: method-independent result containers
- :mod:`~pygenray.validation.compare`: ray and arrival matching, statistics, accuracy
  ratios
- :mod:`~pygenray.validation.reference`: stored numba references
- :mod:`~pygenray.validation.report`: Markdown and JSON reports
"""

from pygenray.validation.compare import (
    DEFAULT_ACCEPTANCE,
    Acceptance,
    Assessment,
    assess,
    compare,
)
from pygenray.validation.methods import available_methods, get_method, register_method
from pygenray.validation.reference import (
    DEFAULT_REFERENCE_DIR,
    generate_reference,
    load_reference,
    validate,
)
from pygenray.validation.scenarios import SCENARIOS, Scenario, get_scenarios

__all__ = [
    "DEFAULT_ACCEPTANCE",
    "DEFAULT_REFERENCE_DIR",
    "SCENARIOS",
    "Acceptance",
    "Assessment",
    "Scenario",
    "assess",
    "available_methods",
    "compare",
    "generate_reference",
    "get_method",
    "get_scenarios",
    "load_reference",
    "register_method",
    "validate",
]
