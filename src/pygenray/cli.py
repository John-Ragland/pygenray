"""
Command line interface: ``pygenray --benchmark``.
"""

import argparse
import datetime
import pathlib
import sys


def _int_list(text):
    try:
        return tuple(int(v) for v in text.split(",") if v)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {text!r}")


def _str_list(text):
    return tuple(v.strip() for v in text.split(",") if v.strip())


def build_parser():
    parser = argparse.ArgumentParser(
        prog="pygenray",
        description="pygenray: 2D ray-based underwater acoustic propagation.",
    )
    parser.add_argument(
        "--benchmark",
        action="store_true",
        help="run the multiprocessing scaling and end-to-end benchmark",
    )
    bench = parser.add_argument_group("benchmark options")
    mode = bench.add_mutually_exclusive_group()
    mode.add_argument("--quick", action="store_const", dest="mode", const="quick",
                      help="~1 min smoke test (easy tiers, 1 repeat)")
    mode.add_argument("--full", action="store_const", dest="mode", const="full",
                      help="1 h+ thorough run (5 repeats, larger fans)")
    bench.add_argument("--tiers", type=_str_list,
                       help="comma-separated environment tiers (const,munk,gm)")
    bench.add_argument("--cpus", type=_int_list,
                       help="comma-separated CPU counts (default: powers of 2 up to N, plus N)")
    bench.add_argument("--repeats", type=int, help="repeats per measurement")
    bench.add_argument("--out", type=pathlib.Path,
                       help="output directory (default: ./pygenray-benchmark-<timestamp>)")
    bench.add_argument("--no-plots", action="store_true", help="skip PNG figures")
    parser.set_defaults(mode="default")
    return parser


def run_benchmark_cli(args):
    from pygenray.benchmark import BenchmarkConfig, run_benchmark
    from pygenray.benchmark import report

    try:
        cfg = BenchmarkConfig.for_mode(
            args.mode, tiers=args.tiers, cpus=args.cpus, repeats=args.repeats
        )
    except ValueError as e:
        print(f"pygenray: error: {e}", file=sys.stderr)
        return 2

    out_dir = args.out or pathlib.Path(
        f"pygenray-benchmark-{datetime.datetime.now():%Y%m%d-%H%M%S}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    log(f"pygenray benchmark ({cfg.mode}): tiers {', '.join(cfg.tiers)}; "
        f"CPUs {', '.join(map(str, cfg.cpus))}; output {out_dir}")
    results = {"host": report.host_info()}
    results.update(run_benchmark(cfg, log=log))

    json_path = report.write_json(results, out_dir / "results.json")
    print(report.format_report(results))
    print(f"results: {json_path}")
    if not args.no_plots:
        for path in report.plot_all(results, out_dir):
            print(f"figure:  {path}")
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.benchmark:
        return run_benchmark_cli(args)
    parser.print_help()
    return 0


if __name__ == "__main__":  # no cov
    sys.exit(main())
