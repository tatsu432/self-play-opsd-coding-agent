"""Reconcile Task 24 metrics and export aggregate-only research tables."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev
from zoneinfo import ZoneInfo

import numpy as np
from analyze_task23 import outcomes_for, read_followup, trace_diagnostics

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import atomic_json
from selfplay_opsd.task21 import PdbRepository
from selfplay_opsd.task24 import ANALYSIS_SEED, anytime_at, evaluation_seed

METRICS = (
    "tokens",
    "reasoning_tokens",
    "tool_tokens",
    "other_sampled_tokens",
    "prompt_tokens",
    "turns",
    "accepted_edits",
    "reads",
    "test_calls",
    "invalid_calls",
    "rejected_edits",
    "generation_seconds",
    "tool_seconds",
    "verifier_seconds",
    "episode_seconds",
    "wall_seconds",
)
Cell = tuple[str, str, str, int, int | None]


def normalized(row: dict, family: str) -> dict:
    timings = row.get("timings", {})
    status = row.get("verifier_status")
    observed_times = [timings.get(key) for key in ("generation", "tool", "verifier")]
    return row | {
        "family": family,
        "truncated": row["failure"] == "truncation",
        "generation_seconds": timings.get("generation"),
        "tool_seconds": timings.get("tool"),
        "verifier_seconds": timings.get("verifier"),
        "episode_seconds": sum(observed_times)
        if all(value is not None for value in observed_times)
        else None,
        "verifier_status": status,
    }


def distribution(values: list[float]) -> dict:
    if not values:
        return {"observed": 0, "mean": None, "p10": None, "median": None, "p90": None}
    q10, median, q90 = np.quantile(values, [0.1, 0.5, 0.9]).tolist()
    return {
        "observed": len(values),
        "mean": float(np.mean(values)),
        "p10": q10,
        "median": median,
        "p90": q90,
    }


def summarize(rows: list[dict]) -> dict:
    successes = sum(row["success"] for row in rows)
    costs = {}
    for field in ("tokens", "episode_seconds"):
        values = [row[field] for row in rows if row.get(field) is not None]
        costs[field] = {
            "observed": len(values),
            "per_verified": sum(values) / successes
            if len(values) == len(rows) and successes
            else None,
        }
    groups = {
        label: {
            metric: distribution([row[metric] for row in subset if row.get(metric) is not None])
            for metric in METRICS
        }
        for label, subset in (
            ("all", rows),
            ("success", [row for row in rows if row["success"]]),
            ("failure", [row for row in rows if not row["success"]]),
        )
    }
    return {
        "attempted": len(rows),
        "verified": successes,
        "accuracy": successes / len(rows),
        "cost_per_verified": costs,
        "truncated": sum(row["truncated"] for row in rows),
        "failures": dict(Counter(row["failure"] for row in rows)),
        "terminations": dict(Counter(row["termination"] for row in rows)),
        "truncation_reasons": dict(Counter(row["termination"] for row in rows if row["truncated"])),
        "distributions": groups,
    }


def paired_contrast(
    cells: list[tuple[float, list[dict]]], metric: str, *, replicates: int = 10_000
) -> dict:
    """Recompute the linear contrast on jointly resampled task-family blocks."""
    lookup = [{row["task_id"]: row for row in rows} for _, rows in cells]
    if any(len(index) != len(rows) for index, (_, rows) in zip(lookup, cells, strict=True)):
        raise ValueError("Duplicate task in a paired cell")
    tasks = sorted(lookup[0])
    if not tasks or any(set(index) != set(tasks) for index in lookup):
        raise ValueError("Paired cells must contain the same tasks")
    families = [[index[task]["family"] for task in tasks] for index in lookup]
    if any(values != families[0] for values in families):
        raise ValueError("Paired cells disagree on task families")
    numerator = metric.removesuffix("_per_verified")
    values = [[index[task].get(numerator) for task in tasks] for index in lookup]
    if any(value is None for cell in values for value in cell):
        return {
            "estimate": None,
            "ci95": None,
            "attempts_per_cell": len(tasks),
            "defined_replicates": 0,
        }
    groups = sorted(set(families[0]))
    codes = np.array([groups.index(family) for family in families[0]])
    rng = np.random.default_rng(ANALYSIS_SEED)
    weights = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=replicates)
    counts = np.bincount(codes)
    coefficients = np.array([coefficient for coefficient, _ in cells])
    draws, points = [], []
    for index, observed in zip(lookup, values, strict=True):
        totals = np.bincount(codes, weights=observed)
        denominator = counts
        if metric.endswith("_per_verified"):
            denominator = np.bincount(codes, weights=[index[task]["success"] for task in tasks])
        points.append(totals.sum() / denominator.sum() if denominator.sum() else np.nan)
        numerator_draw = weights @ totals
        denominator_draw = weights @ denominator
        draws.append(
            np.divide(
                numerator_draw,
                denominator_draw,
                out=np.full(replicates, np.nan),
                where=denominator_draw != 0,
            )
        )
    point = float(coefficients @ points)
    values = coefficients @ np.asarray(draws)
    finite = values[np.isfinite(values)]
    return {
        "estimate": point if np.isfinite(point) else None,
        "ci95": np.quantile(finite, [0.025, 0.975]).tolist() if len(finite) else None,
        "defined_replicates": len(finite),
        "attempts_per_cell": len(tasks),
        "families": len(groups),
    }


def key_fields(key: Cell) -> dict:
    split, budget, method, seed, inference = key
    return {
        "dataset": split,
        "budget": budget,
        "method": method,
        "training_seed": seed,
        "inference_seed": inference,
    }


def add_historical(args: argparse.Namespace, data: dict[Cell, list[dict]], traces: dict) -> None:
    if not args.dataset:
        return
    repository = PdbRepository(args.dataset)
    family = {
        task.task_id: oracle.provenance["family_id"]
        for split in repository.partition_names()
        for task, oracle in repository.tasks(split)
    }
    registry = {}
    primary = "primary_final"
    for seed in (2026, 2027):
        suffix = "-seed2027" if seed == 2027 else ""
        for method in ("Initial", "Control", "A", "B", "C", "D"):
            if method in {"C", "D"}:
                prefix = "seed2027-" if seed == 2027 else ""
                receipts = [
                    args.task22 / f"{prefix}{method}-{split}-verified.json"
                    for split in ("primary", "transfer")
                ]
            else:
                arm = "control" if method in {"Initial", "Control"} else method
                exposure = "base" if method == "Initial" else "endpoint"
                receipts = [args.task21 / f"final-{seed}-{arm}-{exposure}-verified.json"]
            if not all(path.is_file() for path in receipts):
                continue
            splits, records = outcomes_for(list(map(str, receipts)), args.artifacts, repository)
            record = records[0]
            if method in {"C", "D"}:
                config = Path(f"configs/task22{suffix}-main.json")
            else:
                config = Path(f"configs/task21-main{'-2027' if seed == 2027 else ''}.json")
            registry[f"{seed}-{method}"] = {
                "identity": record["identity"],
                "snapshot": record["snapshot"],
                "checkpoint_sha256": record["checkpoint_sha256"],
                "evaluation_config": read_json(config)["episode"],
            }
            for split, (rows, root) in splits.items():
                key = (split, "original", method, seed, None)
                data[key] = [normalized(row, family[row["task_id"]]) for row in rows]
                path = root / "evaluation" / f"{record['episodes']:04d}" / split / "tasks"
                raw = [
                    read_json(path / f"{row['task_id']}.json")
                    for row in rows
                    if (path / f"{row['task_id']}.json").is_file()
                ]
                if raw and (split == primary or all("repair" in row for row in raw)):
                    traces[key] = {"observed": len(raw), **trace_diagnostics(raw)}
    allocation_path = args.task23 / "followup-accounting.json"
    if not allocation_path.is_file():
        return
    allocations = read_json(allocation_path)
    reconciled = {
        row["cell"]
        for row in allocations
        if row["state"] == "COMPLETED" and row["exit_code"] == "0:0"
    }
    accepted_path = args.task23 / "ood-validation/complete.json"
    for kind in ("relaxed", "ood"):
        if kind == "ood" and not accepted_path.is_file():
            continue
        accepted = read_json(accepted_path) if kind == "ood" else None
        if not registry:
            continue
        accepted_cells = {f"{kind}-{name}" for name in registry}
        followups = read_followup(
            args.task23, kind, registry, accepted, reconciled & accepted_cells
        )
        for name, splits in followups.items():
            seed, method = name.split("-", 1)
            for split, rows in splits.items():
                data[
                    split, "relaxed" if kind == "relaxed" else "original", method, int(seed), None
                ] = [normalized(row, row["family"]) for row in rows]


def add_new(private: Path, data: dict[Cell, list[dict]], offline: dict) -> None:
    ledger = private / "followup-accounting.json"
    if not ledger.is_file():
        return
    completed = {
        (row["cell"], row["stage"])
        for row in read_json(ledger)
        if row["state"] == "COMPLETED" and row["exit_code"] == "0:0"
    }
    for path in sorted((private / "evaluations").glob("*/complete.json")):
        if (path.parent.name, "eval") not in completed:
            continue
        record = read_json(path)
        identity = record["identity"]
        manifest = read_json(path.with_name("manifest.json"))
        if identity != manifest["identity"] or digest(identity) != manifest["identity_sha256"]:
            raise ValueError("Task 24 completion does not verify against its manifest")
        key = (
            identity["split"],
            identity["kind"],
            identity["method"],
            identity["training_seed"],
            identity["inference_seed"],
        )
        if key in data:
            raise ValueError("Multiple identities claim the same analysis cell")
        if [row["task_id"] for row in record["rows"]] != identity["tasks"]:
            raise ValueError("Task 24 completion does not cover the frozen task set")
        for row in record["rows"]:
            expected = {
                "task": row["task_id"],
                "seed": evaluation_seed(
                    identity["training_seed"],
                    identity["inference_seed"],
                    identity["split"],
                    row["task_id"],
                ),
                "evaluation": manifest["identity_sha256"],
            }
            if row["identity"] != expected:
                raise ValueError("Task record belongs to a different evaluation identity")
        data[key] = [normalized(row, row["family"]) for row in record["rows"]]
        diagnostic = path.with_name("complete-offline.json")
        if diagnostic.is_file() and (path.parent.name, "offline") in completed:
            artifact = read_json(diagnostic)
            if (
                artifact["identity"] != identity
                or [row["episode"] for row in artifact["rows"]] != record["rows"]
            ):
                raise ValueError("Offline states do not match completed inference")
            offline[key] = artifact["rows"]


def contrasts(data: dict[Cell, list[dict]]) -> list[dict]:
    rows = []
    metrics = (
        "success",
        "tokens",
        "episode_seconds",
        "truncated",
        "tokens_per_verified",
        "episode_seconds_per_verified",
    )
    for split in sorted({key[0] for key in data}):
        for decoding in sorted({key[-1] for key in data}, key=lambda value: value or 0):
            for budget in ("original", "relaxed", "generous", "interactions", "total", "tight"):
                for right, left in (
                    ("B", "Control"),
                    ("B", "Aprime"),
                    ("Aprime", "A"),
                    ("Aprime", "Control"),
                    ("B", "A"),
                ):
                    for reference in (
                        (None, "original")
                        if budget != "original" and right == "B" and left == "Control"
                        else (None,)
                    ):
                        specifications = [(budget, right, 1), (budget, left, -1)]
                        if reference:
                            specifications += [(reference, right, -1), (reference, left, 1)]
                        for seeds in ((2026,), (2027,), (2026, 2027)):
                            keys = [
                                (split, name, method, seed, decoding)
                                for seed in seeds
                                for name, method, _ in specifications
                            ]
                            if any(key not in data for key in keys):
                                continue
                            inputs = [
                                (weight / len(seeds), data[key])
                                for key, (_, _, weight) in zip(
                                    keys, specifications * len(seeds), strict=True
                                )
                            ]
                            for metric in metrics:
                                rows.append(
                                    {
                                        "dataset": split,
                                        "budget": budget,
                                        "reference_budget": reference,
                                        "method": right,
                                        "reference_method": left,
                                        "metric": metric,
                                        "training_seeds": ",".join(map(str, seeds)),
                                        "inference_seed": decoding,
                                        **paired_contrast(inputs, metric),
                                    }
                                )
    return rows


def factorial(data: dict[Cell, list[dict]]) -> list[dict]:
    comparisons = {
        "physical_at_advertised_4096": {"p2": 1, "original": -1},
        "physical_at_advertised_6144": {"relaxed": 1, "p3": -1},
        "advertised_at_enforced_4096": {"p3": 1, "original": -1},
        "advertised_at_enforced_6144": {"relaxed": 1, "p2": -1},
        "physical_by_advertised": {"relaxed": 1, "p3": -1, "p2": -1, "original": 1},
    }
    results = []
    for method in ("Control", "B"):
        for seeds in ((2026,), (2027,), (2026, 2027)):
            for name, weights in comparisons.items():
                keys = {
                    budget: [("primary_final", budget, method, seed, None) for seed in seeds]
                    for budget in (*weights, "p2", "p3")
                }
                if any(key not in data for cells in keys.values() for key in cells):
                    continue
                eligible = {row["task_id"] for row in data[keys["p2"][0]]}
                inputs = [
                    (weight / len(seeds), [row for row in data[key] if row["task_id"] in eligible])
                    for budget, weight in weights.items()
                    for key in keys[budget]
                ]
                for metric in ("success", "tokens", "episode_seconds", "truncated"):
                    results.append(
                        {
                            "method": method,
                            "contrast": name,
                            "metric": metric,
                            "training_seeds": ",".join(map(str, seeds)),
                            **paired_contrast(inputs, metric),
                        }
                    )
    return results


def released_baseline(path: Path) -> dict:
    with path.open() as stream:
        cells = list(csv.DictReader(stream))
    if len(cells) != 12 or {int(row["total"]) for row in cells} != {64}:
        raise ValueError("Task 23 release does not contain the full budget comparison")
    counts = {
        key: sum(int(row[key]) for row in cells)
        for key in (
            "total",
            "original_verified",
            "relaxed_verified",
            "gains",
            "losses",
            "original_truncations",
            "relaxed_truncations",
        )
    }
    by_cell = {row["configuration"]: row for row in cells}
    gaps = {}
    for condition in ("original", "relaxed"):
        gaps[condition] = mean(
            (
                int(by_cell[f"{seed}-B"][f"{condition}_verified"])
                - int(by_cell[f"{seed}-Control"][f"{condition}_verified"])
            )
            / 64
            for seed in (2026, 2027)
        )
    relaxed_b = mean(float(by_cell[f"{seed}-B"]["relaxed_mean_seconds"]) for seed in (2026, 2027))
    relaxed_control = mean(
        float(by_cell[f"{seed}-Control"]["relaxed_mean_seconds"]) for seed in (2026, 2027)
    )
    return counts | {
        "b_minus_control": gaps,
        "method_budget_interaction": gaps["relaxed"] - gaps["original"],
        "relaxed_b_fraction_less_measured_time": 1 - relaxed_b / relaxed_control,
        "accuracy_by_cell": [
            {
                "method": row["configuration"].split("-", 1)[1],
                "training_seed": int(row["configuration"].split("-", 1)[0]),
                "budget": budget,
                "accuracy": int(row[f"{budget}_verified"]) / int(row["total"]),
            }
            for row in cells
            for budget in ("original", "relaxed")
        ],
    }


def training_seed_summaries(cells: list[tuple[dict, dict]]) -> list[dict]:
    groups: dict[tuple, list[float]] = {}
    for meta, summary in cells:
        key = (meta["dataset"], meta["budget"], meta["method"], meta["inference_seed"])
        groups.setdefault(key, []).append(summary["accuracy"])
    return [
        {
            "dataset": key[0],
            "budget": key[1],
            "method": key[2],
            "inference_seed": key[3],
            "training_seeds": len(rates),
            "mean_accuracy": mean(rates),
            "training_seed_sd": stdev(rates) if len(rates) > 1 else None,
        }
        for key, rates in sorted(groups.items(), key=lambda pair: str(pair[0]))
    ]


def inference_seed_summaries(cells: list[tuple[dict, dict]]) -> list[dict]:
    groups: dict[tuple, list[tuple[int, float]]] = {}
    for meta, summary in cells:
        if meta["inference_seed"] is None:
            continue
        key = (meta["dataset"], meta["budget"], meta["method"], meta["training_seed"])
        groups.setdefault(key, []).append((meta["inference_seed"], summary["accuracy"]))
    return [
        {
            "dataset": key[0],
            "budget": key[1],
            "method": key[2],
            "training_seed": key[3],
            "inference_seeds": ",".join(str(seed) for seed, _ in sorted(values)),
            "mean_accuracy": mean(rate for _, rate in values),
            "inference_seed_sd": stdev(rate for _, rate in values) if len(values) > 1 else None,
        }
        for key, values in sorted(groups.items(), key=lambda pair: str(pair[0]))
    ]


def compute_accounting(args: argparse.Namespace) -> list[dict]:
    sources = [
        ("task23", args.task23 / "followup-accounting.json"),
        ("task24", args.private / "followup-accounting.json"),
    ]
    seen = set()
    rows = []
    for study, path in sources:
        if not path.is_file():
            continue
        for row in read_json(path):
            if row["job"] in seen:
                raise ValueError("Duplicate physical Slurm job in compute accounting")
            seen.add(row["job"])
            rows.append({"study": study} | row)
    return rows


def training_evidence(
    args: argparse.Namespace, accounting: list[dict]
) -> tuple[list[dict], list[dict]]:
    released = read_json(args.released_sensitivity.with_name("statistics.json"))
    curves = []
    strengths = []
    for cell in released["cells"].values():
        method, seed = cell["method"], cell["seed"]
        if method not in {"Control", "A", "B"}:
            continue
        curves.extend({"method": method, "training_seed": seed, **row} for row in cell["curves"])
        for batch in cell["batches"]:
            strengths.append(
                {
                    "method": method,
                    "training_seed": seed,
                    "iteration": batch["iteration"],
                    "attempted_episodes": batch["episode"],
                    "rl_norm": batch["rl_norm"],
                    "weighted_opsd_to_rl": batch["weighted_ratio"],
                    "raw_opsd_norm": batch["opsd_norm"],
                    "rl_opsd_cosine": batch["rl_opsd_cosine"],
                    "clipped": batch["joint_clip"],
                }
            )
    eastern = ZoneInfo("America/New_York")
    for seed in (2026, 2027):
        name = f"A-seed{seed}"
        root = args.private / "evaluations" / name
        marker = root / "complete-main.json"
        if not marker.is_file() or read_json(marker)["episodes"] != 512:
            continue
        allocations = {
            row["job"]: row
            for row in accounting
            if row["cell"] == name and row.get("stage") == "train"
        }
        if not any(
            row["state"] == "COMPLETED" and row["exit_code"] == "0:0"
            for row in allocations.values()
        ):
            continue
        control = read_json(root / "control.json")
        coefficient = control["calibrated_ungated_scale"]
        for path in sorted((root / "iterations").glob("*.json")):
            record = read_json(path)
            metrics = record["metrics"]
            episodes = record["episodes"]
            if metrics:
                rl = metrics["rl"]["norm"]
                auxiliary = metrics["opsd"]["gradient_norm"]
                strengths.append(
                    {
                        "method": "Aprime",
                        "training_seed": seed,
                        "iteration": record["iteration"],
                        "attempted_episodes": episodes,
                        "rl_norm": rl,
                        "raw_opsd_norm": auxiliary,
                        "weighted_opsd_norm": coefficient * auxiliary,
                        "weighted_opsd_to_rl": coefficient * auxiliary / rl if rl else None,
                        "rl_opsd_cosine": metrics["opsd"]["rl_cosine"],
                        "coefficient": coefficient,
                        "clipped": metrics["shared"]["joint_clip"],
                        "joint_gradient_norm": metrics["shared"]["joint_gradient_norm"],
                        "online_reward": metrics["student"]["verified"] / metrics["batch_episodes"]
                        if metrics["batch_episodes"]
                        else None,
                        "proposer_valid": metrics["proposer"]["valid"],
                        "proposer_attempted": metrics["proposer"]["attempted"],
                        "proposer_difficulty": metrics["proposer"]["mean_solve_rate"],
                        "student_tokens": metrics["student_tokens"],
                        "proposer_tokens": metrics["proposer"]["generated_tokens"],
                        "all_failed_groups": metrics["student"]["all_fail_groups"],
                        "all_successful_groups": metrics["student"]["all_pass_groups"],
                        **{f"seconds_{key}": value for key, value in metrics["timing"].items()},
                    }
                )
            dev = root / "evaluation" / f"{episodes:04d}" / "dev_monitor" / "summary.json"
            if not dev.is_file():
                continue
            outcome = read_json(dev)
            if outcome["snapshot"] != record["snapshot"]:
                raise ValueError("Development record differs from the A-prime checkpoint")
            seconds = None
            if record["allocation"] in allocations:
                timestamp = record["recorded_at"]
                starts = [
                    (
                        datetime.fromisoformat(row["start"]).replace(tzinfo=eastern).timestamp(),
                        row["gpu_seconds"],
                    )
                    for row in allocations.values()
                    if row["gpu_seconds"] and row["start"] not in {"None", "Unknown"}
                ]
                seconds = sum(
                    min(gpu_seconds, max(0, timestamp - start)) for start, gpu_seconds in starts
                )
            curves.append(
                {
                    "method": "Aprime",
                    "training_seed": seed,
                    "episodes": episodes,
                    "h200_hours": seconds / 3600 if seconds is not None else None,
                    "student_tokens": metrics.get("student_tokens", 0),
                    "steps": record["iteration"],
                    "count": len(outcome["tasks"]),
                    "verified": sum(row["success"] for row in outcome["tasks"]),
                    "rate": mean(row["success"] for row in outcome["tasks"]),
                }
            )
    return curves, strengths


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        with path.open("w", newline="") as stream:
            writer = csv.DictWriter(
                stream,
                lineterminator="\n",
                fieldnames=list(dict.fromkeys(key for row in rows for key in row)),
            )
            writer.writeheader()
            writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task21", type=Path, default=Path("runs/task21"))
    parser.add_argument("--task22", type=Path, default=Path("runs/task22"))
    parser.add_argument("--task23", type=Path, default=Path("runs/task23"))
    parser.add_argument("--private", type=Path, default=Path("runs/task24"))
    parser.add_argument("--artifacts", type=Path, default=Path("runs/hpc/yale-hpc-cpsc4880"))
    parser.add_argument("--dataset", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--released-sensitivity", type=Path, default=Path("docs/figures/task23/sensitivity.csv")
    )
    args = parser.parse_args()
    data: dict[Cell, list[dict]] = {}
    traces: dict[Cell, dict] = {}
    offline: dict[Cell, list[dict]] = {}
    add_historical(args, data, traces)
    add_new(args.private, data, offline)
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    cells = [
        (
            key_fields(key),
            summarize(rows) | {"accuracy_ci95": paired_contrast([(1, rows)], "success")["ci95"]},
        )
        for key, rows in data.items()
    ]
    comparisons = contrasts(data)
    diagnostics = factorial(data)
    accounting = compute_accounting(args)
    curves, strengths = training_evidence(args, accounting)
    anytime, behavior, prefixes = [], [], []
    for key, rows in offline.items():
        details = [row["behavior"] for row in rows]
        for metric in details[0]:
            observed = [float(row[metric]) for row in details if row[metric] is not None]
            behavior.append(
                key_fields(key)
                | {"metric": metric, "attempted": len(rows), **distribution(observed)}
            )
        for cutoff in rows[0]["fixed_prompt_prefix"]:
            passes = [row["fixed_prompt_prefix"][cutoff] for row in rows]
            prefixes.append(
                key_fields(key)
                | {"tokens": int(cutoff), "attempted": len(passes), "verified": sum(passes)}
            )
        maximum = max(row["episode"]["tokens"] for row in rows)
        for cutoff in sorted({0, maximum, *range(512, maximum, 512)}):
            scores = [anytime_at(row["states"], cutoff) for row in rows]
            anytime.append(
                key_fields(key)
                | {
                    "tokens": cutoff,
                    "attempted": len(scores),
                    "oracle_hits": sum(score[0] for score in scores),
                    "current_repairs": sum(score[1] for score in scores),
                }
            )
    atomic_json(
        output / "statistics.json",
        {
            "cells": [meta | summary for meta, summary in cells],
            "paired_contrasts": comparisons,
            "factorial": diagnostics,
            "training_seed_summaries": training_seed_summaries(cells),
            "inference_seed_summaries": inference_seed_summaries(cells),
            "compute_accounting": accounting,
            "training_curves": curves,
            "training_strengths": strengths,
            "released_baseline": released_baseline(args.released_sensitivity),
            "anytime": anytime,
            "behavior": behavior,
            "fixed_prompt_prefix": prefixes,
            "historical_trace_diagnostics": [key_fields(key) | row for key, row in traces.items()],
            "analysis_seed": ANALYSIS_SEED,
            "bootstrap_replicates": 10000,
        },
    )
    write_csv(
        output / "inference-budget-results.csv",
        [
            meta | {key: summary[key] for key in ("attempted", "verified", "accuracy", "truncated")}
            for meta, summary in cells
        ],
    )
    write_csv(
        output / "inference-cost-results.csv",
        [
            meta
            | {
                "group": group,
                "metric": metric,
                "per_verified": (
                    summary["cost_per_verified"].get(metric, {}).get("per_verified")
                    if group == "all"
                    else None
                ),
            }
            | distribution
            for meta, summary in cells
            for group, values in summary["distributions"].items()
            for metric, distribution in values.items()
        ],
    )
    write_csv(output / "paired-budget-interactions.csv", comparisons)
    write_csv(output / "anytime-repair-results.csv", anytime)
    write_csv(output / "behavior-results.csv", behavior)
    write_csv(output / "fixed-prompt-prefix-results.csv", prefixes)
    write_csv(output / "advertised-enforced-budget.csv", diagnostics)
    write_csv(output / "compute-accounting.csv", accounting)
    write_csv(output / "training-compute-results.csv", curves)
    write_csv(output / "strength-matched-ablation.csv", strengths)


if __name__ == "__main__":
    main()
