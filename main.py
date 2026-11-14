"""Author: Melvin Man
Role: Optimization Modeling & Pipeline Architecture

Command-line entry for the Project F screening pipeline.
"""

from __future__ import annotations

import argparse
import os
import sys

os.environ.setdefault("MPLBACKEND", "Agg")

from src.experiments import run_milestone_1, run_milestone_2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Prescriptive screening pipeline: open p community-hall sites and "
            "assign each demand zone to one open site under geography, distance, "
            "and load-concentration constraints."
        ),
    )
    parser.add_argument(
        "--milestone",
        type=int,
        choices=(1, 2),
        required=True,
        help=(
            "1 = headline audit, solves, provisional D_max, fig1, and handover. "
            "2 = run milestone 1, then budget, Pareto, need, site-filter, and "
            "disruption experiments, and refresh the headline at the Pareto knee."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.milestone == 1:
        result = run_milestone_1()
    elif args.milestone == 2:
        result = run_milestone_2()
    else:
        raise AssertionError(f"Unhandled milestone {args.milestone}")
    print("Wrote:")
    for path in result.paths:
        print(f"  {path}")
    print(
        f"Headline D_max ({result.d_max_rule}): {result.headline_d_max}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
