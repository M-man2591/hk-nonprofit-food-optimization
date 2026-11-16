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
from src.export_gis_and_tableau import run_gis_pack
from src.export_m3_quota_pack import run_m3_quota_pack


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="main.py",
        description=(
            "Prescriptive screening pipeline: open p community-hall sites and "
            "assign each demand zone to one open site under geography, distance, "
            "and load-concentration constraints. "
            "--gis-pack writes coastline maps and Tableau extracts without "
            "running the experiment matrix."
        ),
    )
    parser.add_argument(
        "--milestone",
        type=int,
        choices=(1, 2),
        help=(
            "1 = headline audit, solves, provisional D_max, fig1, and handover. "
            "2 = run milestone 1, then budget, Pareto, need, site-filter, and "
            "disruption experiments, and refresh the headline at the Pareto knee."
        ),
    )
    parser.add_argument(
        "--gis-pack",
        action="store_true",
        help=(
            "Solve the headline case in memory and write expanded coastline maps "
            "plus the Tableau GIS pack. Does not run the experiment matrix and "
            "does not rewrite publication figures or solver CSVs."
        ),
    )
    parser.add_argument(
        "--m3-quota-pack",
        action="store_true",
        help=(
            "Solve M0, M1-Geo, M3, and M3-Quota in memory and write the "
            "supplementary coastline maps, tables, and formula sheet. "
            "Does not run the experiment matrix and does not rewrite "
            "publication figures or solver CSVs."
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.gis_pack and args.m3_quota_pack:
        parser.error("pass only one of --gis-pack and --m3-quota-pack")
    if args.m3_quota_pack:
        paths = run_m3_quota_pack()
        print("Wrote M3-Quota supplementary pack:")
        for path in paths:
            print(f"  {path}")
        return 0
    if args.gis_pack:
        paths = run_gis_pack()
        print("Wrote GIS / Tableau pack:")
        for path in paths:
            print(f"  {path}")
        return 0
    if args.milestone == 1:
        result = run_milestone_1()
    elif args.milestone == 2:
        result = run_milestone_2()
    else:
        parser.error("--milestone is required unless --gis-pack or --m3-quota-pack is set")
    print("Wrote:")
    for path in result.paths:
        print(f"  {path}")
    print(
        f"Headline D_max ({result.d_max_rule}): {result.headline_d_max}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
