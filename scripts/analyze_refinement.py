"""Reconcile seed-aware repair, compute, and mechanism results from private receipts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

from analyze_task24 import add_historical, add_new, key_fields, normalized, summarize, write_csv

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.seed_statistics import matched_family_effects, paired_seed_statistics
from selfplay_opsd.storage import atomic_json
from selfplay_opsd.task24 import evaluation_seed
from selfplay_opsd.task25 import CONTRASTS, MATRIX


def collect(path: Path, data: dict, diagnostics: dict) -> None:
    accounting_file = path / "accounting.json"
    if not accounting_file.is_file():
        return
    accounting = read_json(accounting_file)
    terminal = {
        (row["cell"], row["stage"])
        for row in accounting
        if row["main_exit_code"] == "0:0" and row["main_state"] == "COMPLETED"
    }
    for folder in sorted(path.iterdir()):
        if (folder.name, "eval") not in terminal or not (folder / "complete.json").is_file():
            continue
        manifest = read_json(folder / "manifest.json")
        result = read_json(folder / "complete.json")
        identity = manifest["identity"]
        if result["identity"] != identity or digest(identity) != manifest["identity_sha256"]:
            raise ValueError("Evaluation receipt identity differs")
        key = tuple(
            identity[name]
            for name in ("split", "kind", "method", "training_seed", "inference_seed")
        )
        if identity.get("balanced_count"):
            key = (key[0] + "_balanced64", *key[1:])
        if key in data or [row["task_id"] for row in result["rows"]] != identity["tasks"]:
            raise ValueError(
                "Evaluation receipt duplicates a completed cell or differs in coverage"
            )
        for row in result["rows"]:
            task = row["task_id"]
            expected_seed = evaluation_seed(key[3], key[4], identity["split"], task)
            if row["identity"] != {
                "task": task,
                "seed": expected_seed,
                "evaluation": manifest["identity_sha256"],
            }:
                raise ValueError("Episode does not use its frozen paired decoding seed")
        data[key] = [normalized(row, row["family"]) for row in result["rows"]]
        marker = folder / "complete-offline.json"
        if marker.is_file() and (folder.name, "offline") in terminal:
            detail = read_json(marker)
            if (
                detail["identity"] != identity
                or [r["episode"] for r in detail["rows"]] != result["rows"]
            ):
                raise ValueError("Offline verifier receipts differ from completed inference")
            diagnostics[key] = detail["rows"]


def comparisons(data: dict, metric: str = "success") -> list[dict]:
    result = []
    panels = sorted(
        {(split, budget, decoding) for split, budget, _, _, decoding in data},
        key=lambda key: (key[0], key[1], key[2] is not None, key[2] or 0),
    )
    for split, budget, decoding in panels:
        methods: dict[str, dict] = defaultdict(dict)
        for (cohort, policy, method, seed, decode), rows in data.items():
            if (cohort, policy, decode) == (split, budget, decoding):
                methods[method][seed] = {(row["task_id"], str(decode)): row for row in rows}
        for index, (after, before) in enumerate(CONTRASTS):
            seeds = sorted(methods.get(after, {}).keys() & methods.get(before, {}).keys())
            if not seeds:
                continue
            groups, coverage = {}, None
            for seed in seeds:
                a, b = methods[after][seed], methods[before][seed]
                pair_tasks = {(key, row["family"]) for key, row in a.items()}
                if coverage is not None and pair_tasks != coverage:
                    raise ValueError("Matched training seeds must share the same family panel")
                coverage = pair_tasks
                if any(x.get(metric) is None for x in (*a.values(), *b.values())):
                    continue
                groups[seed] = matched_family_effects(a, b, metric)
            if groups:
                result.append(
                    {
                        "dataset": split,
                        "budget": budget,
                        "inference_seed": decoding,
                        "after": after,
                        "before": before,
                        "metric": metric,
                        "role": "primary"
                        if index < 3
                        else "secondary"
                        if index < 5
                        else "exploratory",
                        **paired_seed_statistics(groups),
                    }
                )
    return result


def elapsed_at(allocations: list[dict], timestamp: float) -> float | None:
    if not allocations:
        return None
    seconds = 0.0
    for row in allocations:
        if row.get("start") in {None, "", "None", "Unknown", "N/A"}:
            continue
        start = datetime.fromisoformat(row["start"]).replace(tzinfo=ZoneInfo("America/New_York"))
        seconds += max(0, min(row["elapsed_seconds"], timestamp - start.timestamp())) * row["gpus"]
    return seconds / 3600


def training_curves(task25: Path, historical: Path) -> tuple[list[dict], list[dict]]:
    import csv

    with historical.open(newline="") as stream:
        curves = [
            {
                **row,
                **{
                    key: int(row[key]) if row[key] else None
                    for key in (
                        "training_seed",
                        "count",
                        "episodes",
                        "steps",
                        "student_tokens",
                        "proposer_tokens",
                        "verified",
                    )
                },
                "rate": float(row["rate"]),
                "h200_hours": float(row["h200_hours"]) if row["h200_hours"] else None,
            }
            for row in csv.DictReader(stream)
        ]
    completion = []
    ledger = task25 / "accounting.json"
    accounting = read_json(ledger) if ledger.is_file() else []
    for seed, methods in MATRIX.items():
        for method in methods:
            cell = f"{method}-seed{seed}"
            root = task25 / cell
            allocations = [
                row for row in accounting if row["cell"] == cell and row["stage"] == "train"
            ]
            records = [read_json(path) for path in sorted((root / "iterations").glob("*.json"))]
            record_by_episodes = {row["episodes"]: row for row in records}
            tokens, proposer_tokens, optimizer_steps = 0, 0, 0
            for episode, row in sorted(record_by_episodes.items()):
                metrics = row["metrics"]
                tokens = metrics.get("student_tokens", tokens)
                proposer_tokens += metrics.get("proposer", {}).get("generated_tokens", 0)
                optimizer_steps += int(metrics.get("shared", {}).get("optimizer_step", False))
                evaluation = root / f"evaluation/{episode:04d}/dev_monitor/summary.json"
                if evaluation.is_file():
                    result = read_json(evaluation)
                    if (
                        result["identity"] != row["identity"]
                        or result["snapshot"] != row["snapshot"]
                    ):
                        raise ValueError("Development summary does not match its milestone")
                    curves.append(
                        {
                            "method": method,
                            "training_seed": seed,
                            "episodes": episode,
                            "count": result["count"],
                            "verified": result["verified"],
                            "rate": result["verified"] / result["count"],
                            "steps": optimizer_steps,
                            "student_tokens": tokens,
                            "proposer_tokens": proposer_tokens,
                            "h200_hours": elapsed_at(allocations, row["recorded_at"])
                            if episode
                            else 0,
                        }
                    )
            marker = root / "endpoint-verified.json"
            completion.append(
                {
                    "cell": cell,
                    "method": method,
                    "training_seed": seed,
                    "last_complete_episodes": max(record_by_episodes, default=None),
                    "state": "verified"
                    if marker.is_file()
                    else allocations[-1]["state"]
                    if allocations
                    else "missing",
                    "h200_hours": sum(row.get("gpu_seconds", 0) for row in allocations) / 3600,
                }
            )
    return curves, completion


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task21", type=Path, required=True)
    parser.add_argument("--task22", type=Path, required=True)
    parser.add_argument("--task23", type=Path, required=True)
    parser.add_argument("--task24", type=Path, required=True)
    parser.add_argument("--task25", type=Path, default=Path("runs/task25"))
    parser.add_argument("--task26", type=Path, default=Path("runs/task26"))
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    data, traces, offline = {}, {}, {}
    add_historical(SimpleNamespace(**vars(args)), data, traces)
    add_new(args.task24, data, offline)
    for path in (args.task25, args.task26):
        collect(path, data, offline)
    cells = [
        key_fields(key) | summarize(rows)
        for key, rows in sorted(data.items(), key=lambda item: str(item[0]))
    ]
    paired = [
        result
        for metric in ("success", "tokens", "episode_seconds")
        for result in comparisons(data, metric)
    ]
    curves, completion = training_curves(
        args.task25, Path("docs/figures/task24/training-compute-results.csv")
    )
    accounting = [
        row
        for path in (args.task25, args.task26)
        if (path / "accounting.json").exists()
        for row in read_json(path / "accounting.json")
    ]
    behavior = []
    for key, rows in offline.items():
        if not rows:
            continue
        for metric in rows[0]["behavior"]:
            values = [
                row["behavior"][metric] for row in rows if row["behavior"][metric] is not None
            ]
            behavior.append(
                key_fields(key)
                | {
                    "metric": metric,
                    "observed": len(values),
                    "mean": sum(values) / len(values) if values else None,
                }
            )
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("cells", cells),
        ("contrasts", paired),
        ("learning-curves", curves),
        ("completion", completion),
        ("accounting", accounting),
        ("behavior", behavior),
    ):
        normalized_rows = [
            {
                k: json.dumps(v, sort_keys=True) if isinstance(v, (list, dict)) else v
                for k, v in row.items()
            }
            for row in rows
        ]
        write_csv(args.output / (name + ".csv"), normalized_rows)
    atomic_json(
        args.output / "statistics.json",
        {
            "cells": cells,
            "contrasts": paired,
            "curves": curves,
            "completion": completion,
            "accounting": accounting,
            "behavior": behavior,
        },
    )


if __name__ == "__main__":
    main()
