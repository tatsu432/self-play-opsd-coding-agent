"""Publish checked aggregate tables to the existing W&B research project."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import wandb

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import atomic_json, file_hash

GROUPS = {
    "25": "seed-replication",
    "26": "independent-evaluation",
    "27a": "gating-mechanisms",
    "27b": "longer-horizon",
    "28": "proposer-utility",
}
TABLES = {
    "cells.csv",
    "contrasts.csv",
    "learning-curves.csv",
    "completion.csv",
    "accounting.csv",
    "behavior.csv",
    "gating-summary.csv",
    "proposer-utility-summary.csv",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=GROUPS, required=True)
    parser.add_argument("--aggregates", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(p for p in args.aggregates.iterdir() if p.name in TABLES and p.is_file())
    if not files:
        raise ValueError("A published result needs at least one reproducible aggregate table")
    hashes = {p.name: file_hash(p) for p in files}
    revision = digest(hashes)
    if args.receipt.is_file() and read_json(args.receipt).get("sha256") == revision:
        return
    name = f"task{args.task}-{GROUPS[args.task]}"
    with wandb.init(
        project="self-play-opsd-coding-agent",
        entity=os.getenv("WANDB_ENTITY"),
        group=name,
        name=name,
        id=f"{name}-{revision[:10]}",
        resume="allow",
        job_type="verified-aggregates",
        config={"aggregate_identity": revision, "tables": hashes},
    ) as run:
        artifact = wandb.Artifact(f"{name}-tables", type="evaluation")
        for file in files:
            artifact.add_file(str(file), name=file.name)
        logged = run.log_artifact(artifact)
        logged.wait()
        url = run.url
    atomic_json(args.receipt, {"task": args.task, "sha256": revision, "tables": hashes, "url": url})


if __name__ == "__main__":
    main()
