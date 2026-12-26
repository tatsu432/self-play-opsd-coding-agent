"""Summarize a checksum-verified portable CUDA benchmark without publishing private inputs."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from statistics import mean, median

from dispatch_panel import proof

from selfplay_opsd.core import read_json


def summarize(run: Path, hourly: float | None = None) -> dict:
    if not (run / "cutoff-cleaned").is_file():
        raise ValueError("Reconcile the compute allocation before reporting it")
    output = run / "results"
    frozen = proof(output, "frozen")
    report = proof(output, "diagnostics")
    status = proof(output, "status")
    if any(frozen[key] != report[key] for key in ("workload", "marker", "batch")):
        raise ValueError("The benchmark used different inputs")
    if status["artifact_upload_failed"]:
        raise ValueError("Benchmark upload failed")
    launch = read_json(run / "launch.json")["Instances"][0]["LaunchTime"]
    elapsed = (
        datetime.fromisoformat(status["ended_at"]) - datetime.fromisoformat(launch)
    ).total_seconds()
    if elapsed <= 0:
        raise ValueError("Nonpositive allocation duration")
    reference_trials = next(
        (row["timed"] for row in report["rows"] if row["engine"] == "baseline"),
        [],
    )
    reference_digests = reference_trials[0].get("sample_digests", {}) if reference_trials else {}
    metrics = []
    for row in report["rows"]:
        trials = row["timed"]
        evidence = row.get("matches")
        times = [sample["seconds"] for sample in trials]
        peak = [sample["peak_allocated"] for sample in trials]
        sample_matches = (
            {
                field: all(
                    trial.get("sample_digests", {}).get(field) == expected
                    for trial in reference_trials + trials
                )
                for field, expected in reference_digests.items()
            }
            if trials
            else {}
        )
        metrics.append(
            {
                "engine": row["engine"],
                "batch_size": row["batch_size"],
                "trials": len(trials),
                "seconds": times,
                "median_seconds": median(times) if times else None,
                "median_component_seconds": {
                    key: median(sample["component_ms"][key] for sample in trials) / 1000
                    for key in trials[0].get("component_ms", {})
                }
                if trials
                else {},
                "median_tokens_per_second": median(sample["tokens_per_second"] for sample in trials)
                if trials and "tokens_per_second" in trials[0]
                else None,
                "median_attempts_per_gpu_hour": median(
                    sample["episodes_per_hour"] for sample in trials
                )
                if trials and "episodes_per_hour" in trials[0]
                else None,
                "median_repairs_per_gpu_hour": median(
                    sample["verified_per_hour"] for sample in trials
                )
                if trials and "verified_per_hour" in trials[0]
                else None,
                "sample_matches": sample_matches,
                "peak_mib": max(peak) / 2**20 if peak else None,
                "speedup": row.get("speedup"),
                "exact_match": evidence,
                "oom": row.get("oom", False),
                "skipped": row.get("skipped"),
                "failure_type": row.get("failure", {}).get("type"),
            }
        )
    gpu_samples = [
        (float(utilization), float(memory))
        for _, utilization, memory in csv.reader(report.get("gpu_samples", []))
        if utilization.strip().isdigit() and memory.strip().isdigit()
    ]
    return {
        "workload": report["workload"],
        "fp_precision": report["precision"],
        "cold_seconds": report["cold_seconds"],
        "launch_to_receipt_seconds": elapsed,
        "status": status["exit_code"],
        "gpu_telemetry_samples": len(gpu_samples),
        "mean_sampled_gpu_utilization_pct": mean(value for value, _ in gpu_samples)
        if gpu_samples
        else None,
        "peak_sampled_gpu_memory_mib": max(value for _, value in gpu_samples)
        if gpu_samples
        else None,
        "spot_hourly_assumption_usd": hourly,
        "launch_to_receipt_cost_estimate_usd": elapsed / 3600 * hourly
        if hourly is not None
        else None,
        "metrics": metrics,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("--hourly-spot-price", type=float)
    args = cli.parse_args()
    if args.hourly_spot_price is not None and not 0 < args.hourly_spot_price <= 3:
        cli.error("Specify the observed hourly Spot rate within the reserved limit")
    print(json.dumps(summarize(args.run, args.hourly_spot_price), indent=2, allow_nan=False))
