"""Submit one Task 24 cell through the existing guarded Yale allocation wrapper."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from task23_submit import submit

# This entry point runs on the Yale login host's system Python.
NAMESPACE = "repair-selfplay-2026-task24-v1"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--prior", required=True)
    parser.add_argument(
        "--stage", required=True, choices=("probe", "eval", "offline", "train", "calibrate")
    )
    parser.add_argument("--limit", type=int, choices=(0, 8), default=0)
    parser.add_argument("--wall", type=int, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,99}", args.cell):
        raise ValueError("Invalid Task 24 cell name")
    if args.limit and args.stage != "eval":
        raise ValueError("Only inference evaluation has a timing tranche")
    workspace = Path(__file__).resolve().parents[2].parent
    print(
        json.dumps(
            submit(
                workspace,
                workspace / "runs" / NAMESPACE / args.cell,
                args.prior,
                args.limit,
                args.wall,
                task24_stage=args.stage,
            )
        )
    )


if __name__ == "__main__":
    main()
