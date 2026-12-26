"""Summarize verified timing, telemetry and launch-to-receipt costs by completed panel cell."""

import argparse
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean

from dispatch_panel import proof, validate_rows

from selfplay_opsd.core import read_json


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
    for job in jobs:
        if "result" not in job:
            raise ValueError("Unsettled allocation")
        path = Path(job["result"]["path"])
        frozen = proof(path, "frozen")
        report = proof(path, "diagnostics")
        rows = validate_rows(frozen, report, job["expected"], panel, job["start"], job["stop"])
        offsets = set(range(job["start"], job["start"] + len(rows)))
        if observed & offsets:
            raise ValueError("Duplicate results")
        observed |= offsets
        status = proof(path, "status")
        run = path.parent
        launch = read_json(run / "launch.json")["Instances"][0]["LaunchTime"]
        elapsed = (
            datetime.fromisoformat(status["ended_at"]) - datetime.fromisoformat(launch)
        ).total_seconds()
        if elapsed <= 0 or not (run / "cutoff-cleaned").is_file():
            raise ValueError("Invalid allocation")
        times.append(elapsed)
        by_host[job.get("instance_type", "g6e.4xlarge")].append(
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
