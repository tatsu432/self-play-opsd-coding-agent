"""Compare reconciled training and repair efficiency pilots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from dispatch_panel import proof
from panel_accounting import launch_and_receipt
from summarize_portable_benchmark import summarize

from selfplay_opsd.core import digest


def combined(run: Path) -> dict:
    if not (run / "cutoff-cleaned").is_file():
        raise ValueError("Reconcile the training allocation before reporting it")
    output = run / "results"
    status = proof(output, "status")
    frozen = proof(output, "frozen")
    report = proof(output, "diagnostics")
    execution = frozen["execution"]
    if (
        report["identity"] != digest(frozen)
        or execution["decoder"] not in {"buffered", "streams"}
        or execution["gradient"] != "shared"
        or execution["student_objective"] != "UG"
        or status["artifact_upload_failed"]
    ):
        raise ValueError("Unexpected combined benchmark inputs or receipts")
    benchmark = report["benchmark"]
    pairs = benchmark["timed_pairs"]
    historical = [pair["historical"]["wall_seconds"] for pair in pairs]
    candidate = [pair["candidate"]["wall_seconds"] for pair in pairs]
    if not pairs or any(seconds <= 0 for seconds in historical + candidate):
        raise ValueError("Missing or nonpositive measured update time")
    speedup = median(historical) / median(candidate)
    matching = all(
        pair["historical"][field] == pair["candidate"][field]
        for pair in pairs
        for field in ("evidence", "joint", "dynamic_norm_match")
    )
    recovery = all(
        report[key]
        for key in (
            "same_semantic_batch",
            "same_adapter",
            "same_joint_metrics",
            "same_recovery_state",
        )
    )
    passes = matching and recovery and len(pairs) == 3 and speedup >= 1.1
    if (
        matching != benchmark["matches"]
        or speedup != benchmark["wall_speedup"]
        or passes != benchmark["passes_performance_gate"]
    ):
        raise ValueError("The published timing or qualification decision disagrees with its trials")
    start, end = launch_and_receipt(output)
    return {
        "device": execution["device"],
        "decoder": execution["decoder"],
        "groups_per_update": benchmark["groups_per_update"],
        "historical_wall_seconds": historical,
        "candidate_wall_seconds": candidate,
        "speedup": speedup,
        "matches": matching,
        "exact_recovery": recovery,
        "passes_performance_gate": passes and status["exit_code"] == 0,
        "gpu_window_seconds": (end - start).total_seconds(),
        "exit_code": status["exit_code"],
    }


def repair_comparison(l40s: Path, h100: Path) -> dict:
    runs = [l40s, h100]
    reports = [proof(run / "results", "diagnostics") for run in runs]
    left, right = reports
    if (
        any(r["workload"] != "repair" for r in reports)
        or left["runtime"]["device"] != "NVIDIA L40S"
        or "H100" not in right["runtime"]["device"]
        or any(left[field] != right[field] for field in ("marker", "batch", "precision"))
        or any(
            left["runtime"][field] != right["runtime"][field]
            for field in (
                "model_revision",
                "tokenizer_revision",
                "image",
                "worker_image",
                "packages",
            )
        )
    ):
        raise ValueError("The hardware pilots do not share the same workload and software")
    assessments = []
    for run, report in zip(runs, reports, strict=True):
        baseline = next(row["timed"] for row in report["rows"] if row["engine"] == "baseline")
        candidate = next((row["timed"] for row in report["rows"] if row["engine"] == "streams"), [])
        if any(row["episodes"] != 3 for row in baseline + candidate):
            raise ValueError("A repair trial has incomplete development coverage")
        assessments.append(
            summarize(run)
            | {
                "baseline_trials": len(baseline),
                "baseline_evidence": sorted({row["evidence"] for row in baseline}),
                "baseline_wall_seconds": [row["seconds"] for row in baseline],
                "stream_trials": len(candidate),
                "stream_concurrency": [row["concurrent_turns"] for row in candidate],
                "stream_wall_seconds": [row["seconds"] for row in candidate],
            }
        )
    l40s_summary, h100_summary = assessments
    complete = l40s_summary["baseline_trials"] == h100_summary["baseline_trials"] == 3
    return {
        "l40s": l40s_summary,
        "h100": h100_summary,
        "historical_cross_device_traces_match": (
            l40s_summary["baseline_evidence"] == h100_summary["baseline_evidence"]
            and len(l40s_summary["baseline_evidence"]) == 1
        )
        if complete
        else None,
        "h100_historical_speedup": (
            median(l40s_summary["baseline_wall_seconds"])
            / median(h100_summary["baseline_wall_seconds"])
        )
        if complete
        else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path)
    parser.add_argument("--repair-hardware", nargs=2, type=Path, metavar=("L40S", "H100"))
    args = parser.parse_args()
    if not args.combined and not args.repair_hardware:
        parser.error("Specify the combined update pilot, the paired hardware pilots, or both")
    results = {}
    if args.combined:
        results["combined_training"] = combined(args.combined)
    if args.repair_hardware:
        results["repair_hardware"] = repair_comparison(*args.repair_hardware)
    print(json.dumps(results, indent=2, allow_nan=False))
