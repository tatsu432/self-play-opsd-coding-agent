"""Compare reconciled training and repair efficiency pilots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median

from dispatch_panel import proof
from panel_accounting import launch_and_receipt
from summarize_portable_benchmark import summarize

from selfplay_opsd.core import digest, read_json


def combined(run: Path) -> dict:
    if not (run / "cutoff-cleaned").is_file():
        raise ValueError("Reconcile the training allocation before reporting it")
    output = run / "results"
    status = proof(output, "status")
    frozen = proof(output, "frozen")
    report = proof(output, "diagnostics")
    benchmark = report["benchmark"]
    complete = "identity" in report
    if complete:
        if report["identity"] != digest(frozen):
            raise ValueError("Training diagnostics do not match the frozen execution")
    elif (
        set(report) != {"ready", "benchmark"}
        or report["ready"] is not False
        or set(benchmark) != {"timed_pairs"}
        or status["exit_code"] == 0
    ):
        raise ValueError("Unexpected partial training diagnostics")
    execution = frozen["execution"]
    if (
        execution["decoder"] not in {"buffered", "streams"}
        or execution["gradient"] != "shared"
        or execution["student_objective"] != "UG"
        or status["artifact_upload_failed"]
    ):
        raise ValueError("Unexpected combined benchmark inputs or receipts")
    pairs = benchmark["timed_pairs"]
    historical = [pair["historical"]["wall_seconds"] for pair in pairs]
    candidate = [pair["candidate"]["wall_seconds"] for pair in pairs]
    if not pairs or any(seconds <= 0 for seconds in historical + candidate):
        raise ValueError("Missing or nonpositive measured update time")
    exposures = {
        pair[engine]["episodes"] - frozen["anchor_exposure"]
        for pair in pairs
        for engine in ("historical", "candidate")
    }
    if len(exposures) != 1 or min(exposures) <= 0:
        raise ValueError("Timed updates have different exposure from the same anchor")
    (attempts,) = exposures
    speedup = median(historical) / median(candidate)
    matching = all(
        pair["historical"][field] == pair["candidate"][field]
        for pair in pairs
        for field in ("evidence", "joint", "dynamic_norm_match")
    )
    recovery = (
        all(
            report[key]
            for key in (
                "same_semantic_batch",
                "same_adapter",
                "same_joint_metrics",
                "same_recovery_state",
            )
        )
        if complete
        else None
    )
    passes = matching and recovery is True and len(pairs) == 3 and speedup >= 1.1
    if complete and (
        matching != benchmark["matches"]
        or speedup != benchmark["wall_speedup"]
        or passes != benchmark["passes_performance_gate"]
    ):
        raise ValueError("The published timing or qualification decision disagrees with its trials")
    start, end = launch_and_receipt(output)
    return {
        "device": execution["device"],
        "decoder": execution["decoder"],
        "benchmark_status": "complete" if complete else "partial",
        "groups_per_update": benchmark.get("groups_per_update"),
        "attempts_per_update": attempts,
        "historical_wall_seconds": historical,
        "candidate_wall_seconds": candidate,
        "historical_attempts_per_gpu_hour": attempts * 3600 / median(historical),
        "candidate_attempts_per_gpu_hour": attempts * 3600 / median(candidate),
        "peak_gpu_bytes": {
            engine: max(pair[engine]["peak_gpu_bytes"] for pair in pairs)
            for engine in ("historical", "candidate")
        },
        "speedup": speedup,
        "matches": matching,
        "exact_recovery": recovery,
        "passes_performance_gate": passes and status["exit_code"] == 0,
        "gpu_window_seconds": (end - start).total_seconds(),
        "exit_code": status["exit_code"],
    }


def repair_summary(run: Path, report: dict, reference: dict | None = None) -> dict:
    if report["workload"] != "repair":
        raise ValueError("Expected a full-repair benchmark")
    baseline: list[dict] = next(
        (row["timed"] for row in (reference or report)["rows"] if row["engine"] == "baseline"), []
    )
    candidate: list[dict] = next(
        (row["timed"] for row in report["rows"] if row["engine"] == "streams"), []
    )
    if any(row["episodes"] != 3 or row["seconds"] <= 0 for row in baseline + candidate):
        raise ValueError("A repair trial has incomplete development coverage or invalid timing")
    result = summarize(run)
    complete = len(baseline) == len(candidate) == 3
    speedup = (
        median(row["seconds"] for row in baseline) / median(row["seconds"] for row in candidate)
        if complete
        else None
    )
    exact = len({row["evidence"] for row in baseline + candidate}) == 1 if complete else None
    return result | {
        "device": report["runtime"]["device"],
        "baseline_trials": len(baseline),
        "baseline_evidence": sorted({row["evidence"] for row in baseline}),
        "baseline_wall_seconds": [row["seconds"] for row in baseline],
        "stream_trials": len(candidate),
        "stream_concurrency": [row["concurrent_turns"] for row in candidate],
        "stream_wall_seconds": [row["seconds"] for row in candidate],
        "stream_wall_speedup": speedup,
        "stream_exact_trace_match": exact,
        "passes_repair_gate": (
            exact is True and speedup is not None and speedup >= 1.1 and result["status"] == 0
        ),
    }


def split_update(historical: Path, candidate: Path) -> dict:
    observations = []
    for run, decoder, gradient in (
        (historical, "historical", "historical"),
        (candidate, "buffered", "shared"),
    ):
        output = run / "results"
        frozen = proof(output, "frozen")
        report = proof(output, "diagnostics")
        status = proof(output, "status")
        execution = frozen["execution"]
        if (
            frozen["purpose"] != "portable-on-policy-training-timing"
            or execution["device"] != "NVIDIA L40S"
            or execution["student_objective"] != "UG"
            or (execution["decoder"], execution["gradient"]) != (decoder, gradient)
            or report["identity"] != digest(frozen)
            or report["ready"] is not False
            or status["exit_code"] != 0
            or status["artifact_upload_failed"]
        ):
            raise ValueError("Unexpected full-size update inputs or receipts")
        start, end = launch_and_receipt(output)
        host = read_json(run / "launch.json")["Instances"][0]["InstanceType"]
        frozen["execution"] = {
            k: v for k, v in execution.items() if k not in ("decoder", "gradient")
        }
        observations.append((frozen, host, report["single_update"], (end - start).total_seconds()))
    left, right = observations
    if left[:2] != right[:2] or historical.resolve() == candidate.resolve():
        raise ValueError("The full-size updates require matching inputs and distinct allocations")
    baseline, optimized = left[2], right[2]
    old_seconds, new_seconds = baseline["wall_seconds"], optimized["wall_seconds"]
    attempts = baseline["episodes"] - left[0]["anchor_exposure"]
    if not (attempts > 0 and old_seconds > 0 and new_seconds > 0):
        raise ValueError("Incomplete full-size update measurement")
    return {
        "device": left[0]["execution"]["device"],
        "instance_type": left[1],
        "groups_requested": left[0]["groups_requested"],
        "historical_attempts": attempts,
        "candidate_attempts": optimized["episodes"] - right[0]["anchor_exposure"],
        "historical_wall_seconds": old_seconds,
        "candidate_wall_seconds": new_seconds,
        "historical_peak_gpu_bytes": baseline["peak_gpu_bytes"],
        "candidate_peak_gpu_bytes": optimized["peak_gpu_bytes"],
        "speedup": old_seconds / new_seconds,
        "matches": all(
            baseline[key] == optimized[key] for key in ("evidence", "joint", "dynamic_norm_match")
        ),
        "gpu_window_seconds": [left[3], right[3]],
    }


def same_repair_inputs(left: dict, right: dict) -> bool:
    return (
        left["workload"] == right["workload"] == "repair"
        and all(left[field] == right[field] for field in ("marker", "batch", "precision"))
        and all(
            left["runtime"][field] == right["runtime"][field]
            for field in (
                "model_revision",
                "tokenizer_revision",
                "image",
                "worker_image",
                "packages",
            )
        )
    )


def repair_comparison(reference: Path, alternate: Path) -> dict:
    left, right = (proof(run / "results", "diagnostics") for run in (reference, alternate))
    if (
        not same_repair_inputs(left, right)
        or left["runtime"]["device"] != "NVIDIA L40S"
        or left["runtime"]["device"] == right["runtime"]["device"]
    ):
        raise ValueError("The hardware pilots do not share the same workload and software")
    l40s_summary = repair_summary(reference, left)
    alternate_summary = repair_summary(alternate, right)
    complete = l40s_summary["baseline_trials"] == alternate_summary["baseline_trials"] == 3
    return {
        "l40s": l40s_summary,
        "alternate": alternate_summary,
        "historical_cross_device_traces_match": (
            l40s_summary["baseline_evidence"] == alternate_summary["baseline_evidence"]
            and len(l40s_summary["baseline_evidence"]) == 1
        )
        if complete
        else None,
        "alternate_historical_speedup": (
            median(l40s_summary["baseline_wall_seconds"])
            / median(alternate_summary["baseline_wall_seconds"])
        )
        if complete
        else None,
    }


def resumed_repair(reference: Path, retry: Path) -> dict:
    left, right = (proof(run / "results", "diagnostics") for run in (reference, retry))
    if (
        not same_repair_inputs(left, right)
        or left["runtime"]["device"] != right["runtime"]["device"]
        or any(row["engine"] != "streams" for row in right["rows"])
    ):
        raise ValueError("The repair retry requires the same device, workload and software")
    baseline = repair_summary(reference, left)
    if baseline["baseline_trials"] != 3 or baseline["stream_trials"] != 0:
        raise ValueError(
            "The original run must have three baseline trials and no timed stream trials"
        )
    return repair_summary(retry, right, left) | {
        "baseline_gpu_window_seconds": baseline["launch_to_receipt_seconds"],
        "baseline_status": baseline["status"],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--combined", type=Path)
    parser.add_argument("--split-update", type=Path, nargs=2, metavar=("HISTORICAL", "CANDIDATE"))
    parser.add_argument("--repair", type=Path)
    parser.add_argument("--repair-hardware", nargs=2, type=Path, metavar=("L40S", "ALTERNATE"))
    parser.add_argument("--resumed-repair", nargs=2, type=Path, metavar=("BASELINE", "STREAMS"))
    args = parser.parse_args()
    if not (
        args.combined
        or args.split_update
        or args.repair
        or args.repair_hardware
        or args.resumed_repair
    ):
        parser.error("Specify at least one training or repair pilot")
    results = {}
    if args.combined:
        results["combined_training"] = combined(args.combined)
    if args.split_update:
        results["split_training_update"] = split_update(*args.split_update)
    if args.repair:
        results["repair"] = repair_summary(
            args.repair, proof(args.repair / "results", "diagnostics")
        )
    if args.repair_hardware:
        results["repair_hardware"] = repair_comparison(*args.repair_hardware)
    if args.resumed_repair:
        results["resumed_repair"] = resumed_repair(*args.resumed_repair)
    print(json.dumps(results, indent=2, allow_nan=False))
