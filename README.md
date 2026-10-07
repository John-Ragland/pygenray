# pygenray

[![PyPI - Version](https://img.shields.io/pypi/v/pygenray.svg)](https://pypi.org/project/pygenray)
[![Documentation Status](https://readthedocs.org/projects/pygenray/badge/?version=latest)](https://pygenray.readthedocs.io/en/latest/?badge=latest)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15783849.svg)](https://doi.org/10.5281/zenodo.15783849)
-----

A python package for simulated 2D ray-based acoustic propagation underwater. This package is designed for Acoustic Tomography, and is primarily interested in calculating accurate ray paths and arrival times. This code does not attempt to compute transmission loss.


## Table of Contents

- [Installation](#installation)
- [Benchmark](#benchmark)
- [License](#license)

## Installation

```console
pip install pygenray
```

## Benchmark

Measure multiprocessing scaling and end-to-end (ray fan → eigenray) performance on your machine:

```console
pygenray --benchmark          # ~15-20 min on a 64-core node
pygenray --benchmark --quick  # ~1 min smoke test
pygenray --benchmark --full   # 1 h+, more repeats and larger fans
```

Results are written to `./pygenray-benchmark-<timestamp>/` (`results.json` plus figures). See the [benchmark docs](docs/benchmark.md) for details.

## License

`pygenray` is distributed under the terms of the [MIT](https://spdx.org/licenses/MIT.html) license.
