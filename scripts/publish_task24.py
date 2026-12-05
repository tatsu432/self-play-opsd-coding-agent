"""Publish Task 24 aggregate metrics to the existing W&B project."""

from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

import wandb

from selfplay_opsd.core import digest
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task24 import NAMESPACE

TABLES = {
    "inference": (
        "inference-budget-results",
        "inference-cost-results",
        "paired-budget-interactions",
        "advertised-enforced-budget",
    ),
    "training": ("strength-matched-ablation", "training-compute-results"),
    "offline": ("anytime-repair-results", "behavior-results", "fixed-prompt-prefix-results"),
}
FIGURES = {
    "inference": (
        "01-accuracy-by-budget",
        "02-accuracy-cost",
        "08-transfer-by-repair-complexity",
    ),
    "training": ("05-strength-matched-ablation", "06-development-training-cost"),
    "offline": ("03-anytime-repair", "04-repair-timing"),
}


def value(text: str) -> float | str | None:
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return text


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("aggregates", type=Path)
    parser.add_argument("--private", type=Path, default=Path("runs/task24/wandb"))
    args = parser.parse_args()
    args.private.mkdir(parents=True, exist_ok=True)
    receipt: dict = {}
    for category, names in TABLES.items():
        tables = {}
        hashes = {}
        for name in names:
            path = args.aggregates / f"{name}.csv"
            if path.is_file():
                with path.open() as stream:
                    rows = csv.reader(stream)
                    columns = next(rows)
                    tables[name] = wandb.Table(
                        columns=columns,
                        data=[
                            [
                                col if name == "training_seeds" else value(col)
                                for name, col in zip(columns, row, strict=True)
                            ]
                            for row in rows
                        ],
                    )
                hashes[name] = file_hash(path)
        figures = {}
        for name in FIGURES[category]:
            path = args.aggregates / f"{name}.png"
            if path.is_file():
                figures[name] = wandb.Image(str(path))
                hashes[name] = file_hash(path)
        if not tables and not figures:
            continue
        try:
            with wandb.init(
                entity=os.getenv("WANDB_ENTITY", "tatsu432s"),
                project="self-play-opsd-coding-agent",
                group=NAMESPACE,
                job_type=category,
                name=f"task24-{category}",
                id=digest(hashes)[:24],
                resume="allow",
                dir=str(args.private),
                settings=wandb.Settings(init_timeout=30),
            ) as run:
                run.log(tables | figures)
                receipt[category] = {"url": run.url, "sha256": hashes, "status": "submitted"}
        except Exception as error:
            receipt[category] = {"status": type(error).__name__, "sha256": hashes}
        atomic_json(args.private / "delivery.json", receipt)


if __name__ == "__main__":
    main()
