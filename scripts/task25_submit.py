"""Submit one bounded and idempotent refinement allocation on Yale."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from task23_submit import submit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", required=True)
    parser.add_argument("--prior", required=True)
    parser.add_argument(
        "--stage",
        choices=("train", "eval", "offline", "cohort", "utility", "verify-utility", "gates"),
        required=True,
    )
    parser.add_argument("--wall", required=True, type=int)
    parser.add_argument("--task", choices=(25, 26, 27, 28), type=int, default=25)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9-]{0,99}", args.cell):
        raise ValueError("Invalid refinement cell name")
    workspace = Path(__file__).resolve().parents[2].parent
    directory = workspace / "runs" / f"repair-selfplay-2026-task{args.task}-v1" / args.cell
    print(
        json.dumps(
            submit(
                workspace,
                directory,
                args.prior,
                0,
                args.wall,
                task24_stage=args.stage,
                followup_task=args.task,
            )
        )
    )


if __name__ == "__main__":
    main()
