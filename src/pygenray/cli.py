"""
Command line interface: ``pygenray --benchmark`` and ``pygenray --validate``.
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
                       help="output directory (default: ./pygenray-benchmark-<timestamp>, "
                            "or ./pygenray-validation-<timestamp> with --validate)")
    bench.add_argument("--no-plots", action="store_true", help="skip PNG figures")
    parser.add_argument(
        "--validate",
        action="store_true",
        help="compare a method's results with the stored numba references",
    )
    val = parser.add_argument_group("validation options")
    val.add_argument("--method", default="numba",
                     help="method to validate (default: numba)")
    val.add_argument("--scenarios", type=_str_list,
                     help="comma-separated scenarios (default: all)")
    val.add_argument("--reference-dir", type=pathlib.Path,
                     help="directory of reference .npz files (default: tests/fixtures/reference)")
    val.add_argument("--regenerate-reference", action="store_true",
                     help="re-run numba and numba-tight and overwrite the references")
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


def run_validate_cli(args):
    from pygenray import validation
    from pygenray.validation import report

    def log(msg):
        print(msg, file=sys.stderr, flush=True)

    ref_dir = args.reference_dir or validation.DEFAULT_REFERENCE_DIR
    try:
        scenarios = validation.get_scenarios(args.scenarios)
        validation.get_method(args.method)
    except ValueError as e:
        print(f"pygenray: error: {e}", file=sys.stderr)
        return 2

    if args.regenerate_reference:
        log(f"regenerating references in {ref_dir}")
        for sc in scenarios:
            print(f"reference: {validation.generate_reference(sc, ref_dir, log=log)}")
        return 0

    out_dir = args.out or pathlib.Path(
        f"pygenray-validation-{datetime.datetime.now():%Y%m%d-%H%M%S}"
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    log(f"pygenray validation: method {args.method}; scenarios "
        f"{', '.join(s.name for s in scenarios)}; references {ref_dir}; output {out_dir}")
    try:
        assessments = validation.validate(args.method, [s.name for s in scenarios], ref_dir, log=log)
    except FileNotFoundError as e:
        print(f"pygenray: error: {e}", file=sys.stderr)
        return 2
    meta = {s.name: validation.load_reference(s, ref_dir)[2] for s in scenarios}
    text = report.format_report(assessments, args.method, meta)
    (out_dir / "report.md").write_text(text)
    report.write_json(assessments, out_dir / "results.json", {"method": args.method, "references": meta})
    print(text)
    print(f"report:  {out_dir / 'report.md'}")
    print(f"results: {out_dir / 'results.json'}")
    return 0


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.benchmark:
        return run_benchmark_cli(args)
    if args.validate:
        return run_validate_cli(args)
    parser.print_help()
    return 0


if __name__ == "__main__":  # no cov
    sys.exit(main())
