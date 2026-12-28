"""Summarize verified timing, telemetry and launch-to-receipt costs by completed panel cell."""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from dispatch_panel import failure_without_attempts, proof, validate_rows

from selfplay_opsd.core import read_json


def launch_and_receipt(path: Path) -> tuple[datetime, datetime]:
    run = path.parent
    launch = read_json(run / "launch.json")["Instances"][0]["LaunchTime"]
    start = datetime.fromisoformat(launch)
    interruption = run / "spot-zero-attempts.json"
    status = read_json(interruption) if interruption.is_file() else proof(path, "status")
    end = datetime.fromisoformat(status["ended_at"])
    if end <= start or not (run / "cutoff-cleaned").is_file():
        raise ValueError("Invalid allocation")
    return start, end


def schedule_measurement(jobs: list) -> dict:
    """Measure realized overlap against executing these same allocations serially."""
    if not jobs or any("result" not in job for job in jobs):
        raise ValueError("Panel timing requires settled allocations")
    receipts = [Path(job["result"]["path"]) for job in jobs]
    if len(set(receipts)) != len(receipts):
        raise ValueError("Duplicate panel receipt")
    intervals = [launch_and_receipt(path) for path in receipts]
    serial = sum((end - start).total_seconds() for start, end in intervals)
    span = (max(end for _, end in intervals) - min(start for start, _ in intervals)).total_seconds()
    attempts = sum(len(job["result"]["seconds"]) for job in jobs)
    return dict(
        attempts=attempts,
        allocations=len(jobs),
        first_launch_to_last_receipt_seconds=span,
        summed_launch_to_receipt_seconds=serial,
        concurrency_speedup=serial / span,
        attempts_per_elapsed_hour=attempts * 3600 / span,
        attempts_per_summed_gpu_hour=attempts * 3600 / serial,
    )


def accounting(root: Path, seed: int, arm: str) -> dict:
    panel = read_json(root / "independent-panel-frozen-v2/panel.json")["records"]
    jobs = [
        r
        for r in read_json(root / "panel-dispatch.json")
        if r["expected"]["training_seed"] == seed and r["expected"]["method"] == arm
    ]
    observed = set()
    times = []
    samples = []
    by_host = defaultdict(list)
    bootstrap_failures = 0
    spot_interruptions = 0
    for job in jobs:
        if "result" not in job:
            raise ValueError("Unsettled allocation")
        path = Path(job["result"]["path"])
        start, end = launch_and_receipt(path)
        elapsed = (end - start).total_seconds()
        times.append(elapsed)
        host = job.get("instance_type", "g6e.4xlarge")
        if failure_without_attempts(root, job):
            bootstrap_failures += int(job["result"].get("bootstrap_failed", False))
            spot_interruptions += int(job["result"].get("spot_interrupted_without_attempts", False))
            by_host[host].append(
                dict(
                    attempts=0,
                    tokens=0,
                    generation_seconds=0,
                    task_seconds=0,
                    allocation_seconds=elapsed,
                )
            )
            continue
        frozen = proof(path, "frozen")
        report = proof(path, "diagnostics")
        rows = validate_rows(frozen, report, job["expected"], panel, job["start"], job["stop"])
        offsets = set(range(job["start"], job["start"] + len(rows)))
        if observed & offsets:
            raise ValueError("Duplicate results")
        observed |= offsets
        run = path.parent
        by_host[host].append(
            {
                "attempts": len(rows),
                "tokens": sum(row["tokens"] for row in rows),
                "generation_seconds": sum(row["timings"]["generation"] for row in rows),
                "task_seconds": sum(row["wall_seconds"] for row in rows),
                "allocation_seconds": elapsed,
            }
        )
        directory = run / "progress"
        stem = f"{len(rows):03d}"
        if (directory / f"{stem}.json").exists():
            progress = proof(directory, stem)
            if progress["frozen"] != frozen or progress["diagnostics"] != report:
                raise ValueError("Telemetry does not match final results")
            samples.append(progress)
    if observed != set(range(200)):
        raise ValueError("Incomplete panel")
    gpu = [sample for segment in samples for sample in segment["gpu_seconds_utilization_mib"]]
    cpu_staging = [entry["cpu_model_stage"] for entry in samples if entry.get("cpu_model_stage")]
    return dict(
        cpu_model_staged_allocations=len(cpu_staging),
        mean_cpu_model_stage_seconds=mean(entry["seconds"] for entry in cpu_staging)
        if cpu_staging
        else None,
        seed=seed,
        arm=arm,
        allocations=len(jobs),
        bootstrap_failures=bootstrap_failures,
        spot_interruptions_without_attempts=spot_interruptions,
        by_instance_type={
            host: {key: sum(row[key] for row in records) for key in records[0]}
            for host, records in sorted(by_host.items())
        },
        telemetry_allocations=len(samples),
        launch_to_receipt_hours=sum(times) / 3600,
        gpu_reservation_usd=len(jobs) * 323 * 3 / 60,
        mean_setup_seconds=mean(r["setup"] for r in samples) if samples else None,
        mean_estimated_load_seconds=mean(r["estimated_load_seconds"] for r in samples)
        if samples
        else None,
        mean_sampled_gpu_utilization=mean(s[1] for s in gpu) if gpu else None,
        peak_sampled_memory_mib=max((s[2] for s in gpu), default=None),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seed", type=int, required=True, choices=range(2026, 2030))
    args = cli.parse_args()
    print(
        json.dumps(
            [accounting(args.root, args.seed, arm) for arm in ("B", "UG")],
            indent=2,
            allow_nan=False,
        )
    )
