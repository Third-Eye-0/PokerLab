"""``python -m pokerlab.experiments all`` regenerates every registered figure."""

import argparse
from pathlib import Path

from pokerlab.experiments.registry import run_experiments


def main(arguments: list[str] | None = None) -> None:
    """Command line: run the named experiments and write their outputs."""
    parser = argparse.ArgumentParser(prog="python -m pokerlab.experiments")
    parser.add_argument("experiments", nargs="+", help="ids such as E1.1, a prefix, or 'all'")
    parser.add_argument("--output", type=Path, default=Path("report"), help="output directory")
    parser.add_argument("--quick", action="store_true", help="reduced sizes, for checking")
    options = parser.parse_args(arguments)
    run_experiments(options.experiments, options.output, quick=options.quick)


if __name__ == "__main__":
    main()
