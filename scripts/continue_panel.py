"""Continue a verified endpoint pair once its timing slices settle."""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import fcntl
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

from dispatch_panel import (
    ARMS,
    L40S_HOST_TYPES,
    ROOT,
    SMALL_L40S_ZONES,
    expected_identity,
    proof,
    validate_rows,
)
from panel_accounting import accounting, schedule_measurement
from panel_aws import aws, fetch_telemetry

from selfplay_opsd.core import read_json
from selfplay_opsd.storage import atomic_json, file_hash


def verify_history(root: Path, jobs: list, seed: int = 2026) -> dict[str, set[int]]:
    panel = read_json(root / "independent-panel-frozen-v2/panel.json")["records"]
    identities = {arm: expected_identity(root, seed, arm) for arm in ARMS}
    coverage: dict[str, set[int]] = {arm: set() for arm in ARMS}
    for job in jobs:
        if job["expected"]["training_seed"] != seed:
            continue
        arm = job["expected"]["method"]
        if "result" not in job or job["expected"] != identities[arm]:
            raise ValueError("Unsettled allocation or changed identity")
        result = job["result"]
        path = Path(result["path"])
        if (
            not path.is_relative_to(root)
            or file_hash(path / "diagnostics.json") != result["sha256"]
        ):
            raise ValueError("Panel results moved or changed")
        run = path.parent
        status = proof(path, "status")
        if not (run / "progress" / f"{len(result['seconds']):03d}-proof.json").is_file():
            fetch_telemetry(run)
        if (
            not (run / "cutoff-cleaned").is_file()
            or status["artifact_upload_failed"]
            or read_json(run / "ec2-final-state.json")["State"] != "terminated"
            or any(
                (run / file).read_text().strip() != "0"
                for file in ("stage-volume-count", "attached-volume-count")
            )
        ):
            raise ValueError("Allocation or uploads require reconciliation")
        rows = validate_rows(
            proof(path, "frozen"),
            proof(path, "diagnostics"),
            identities[arm],
            panel,
            job["start"],
            job["stop"],
        )
        if not rows or [row["wall_seconds"] for row in rows] != result["seconds"]:
            raise ValueError("Missing or altered duration records")
        offsets = set(range(job["start"], job["start"] + len(rows)))
        if offsets & coverage[arm]:
            raise ValueError("Overlapping receipts")
        coverage[arm] |= offsets
    return coverage


def cutoff_instance(cell: Path) -> str | None:
    pointer = cell / "gpu-prepared"
    if not pointer.is_file():
        return None
    run = (cell / pointer.read_text().strip()).resolve()
    if run.parent != cell:
        raise ValueError("GPU receipt outside its reservation")
    if not (run / "deadline-verified.json").is_file():
        return None
    instance = (run / "instance").read_text().strip()
    cutoff = read_json(run / "deadline-verified.json")
    if cutoff["State"] != "ENABLED" or json.loads(cutoff["Target"]["Input"]) != {
        "InstanceIds": [instance]
    }:
        raise ValueError("Missing independent GPU cutoff")
    return instance


def staging_instance(cell: Path) -> str | None:
    pointer = cell / "stage-pending"
    if not pointer.is_file():
        return None
    stage = (cell / pointer.read_text().strip()).resolve()
    if stage.parent != cell:
        raise ValueError("Staging receipt outside its reservation")
    if not (stage / "launch.json").is_file():
        return None
    (launch,) = read_json(stage / "launch.json")["Instances"]
    if launch["InstanceType"] != "t3.small":
        raise ValueError("Unexpected staging instance")
    return launch["InstanceId"]


def training_reservations(root: Path) -> list[Path]:
    path = root / "panel-concurrent-training.json"
    if not path.is_file():
        return []
    cells = read_json(path)
    if (
        not isinstance(cells, list)
        or any(
            not isinstance(name, str)
            or not re.fullmatch(r"online-b202[7-9]-(B|UG)-(first|s\d{3})", name)
            for name in cells
        )
        or len(cells) != len(set(cells))
    ):
        raise ValueError("Invalid Phase III training reservations")
    reservations = [(root / name).resolve() for name in cells]
    if any(cell.parent != root for cell in reservations):
        raise ValueError("Training receipt outside the private root")
    return reservations


def staged_training_vcpus(root: Path) -> int:
    """Allow a promised training GPU to start after its CPU stage finishes."""
    pending = 0
    for cell in training_reservations(root):
        if cutoff_instance(cell) is None:
            receipt = read_json(root / "t29/training-reservations" / f"{cell.name}.json")
            slots = receipt["spot_vcpus"]
            if slots not in (8, 16):
                raise ValueError("Invalid training Spot reservation")
            pending += slots
    return pending


def concurrent_training(root: Path) -> tuple[set[str], float]:
    """Allow only the exact, bounded Phase III allocations declared by their launcher."""
    cells = training_reservations(root)
    if not cells:
        return set(), 0.0
    bound = read_json(root / "online-capped-allocation-plan.json")
    training = bound["training"]
    previous = sum(
        1 for pointer in root.glob("online-b*-*/gpu-prepared") if pointer.parent not in cells
    )
    if previous + len(cells) > training["allocations_max"]:
        raise ValueError("Training reservation ceiling exceeded")
    ceiling = training["minutes_max"] * bound["spot_bid_ceiling_per_hour_usd"] / 60 + 3
    permitted = set()
    for cell in cells:
        permitted.update(
            instance for instance in (cutoff_instance(cell), staging_instance(cell)) if instance
        )
    return permitted, len(cells) * ceiling


def active_panel_instances(root: Path, jobs: list) -> set[str]:
    permitted = set()
    for job in jobs:
        if "result" in job:
            continue
        identity = job["expected"]
        seed, arm = identity["training_seed"], identity["method"]
        if (
            seed not in range(2026, 2030)
            or arm not in ARMS
            or not 0 <= job["start"] < job["stop"] <= 200
        ):
            raise ValueError("Invalid panel reservation scope")
        cell = (root / f"panel-b{seed}-{arm}-i{job['start']:03d}").resolve()
        if cell.parent != root or not (cell / "t29-reserved").is_file():
            continue
        permitted.update(
            instance for instance in (cutoff_instance(cell), staging_instance(cell)) if instance
        )
    return permitted


def headroom(
    root: Path,
    jobs: list,
    benchmarks: tuple[Path, ...] = (),
    *,
    permit_active_panel: bool = False,
) -> float:
    if (
        aws("sts", "get-caller-identity", "--query", "Account", "--output", "text")
        != (root / "archive-auth-account").read_text().strip()
    ):
        raise ValueError("Account mismatch")
    project_filters = [
        "Name=tag:Project,Values=repair-selfplay",
        "Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down",
    ]
    query = ["ec2", "describe-instances", "--filters", *project_filters, "--query"]
    benchmark_ceiling = 0.0
    allowed_ids: set[str] = set()
    benchmark_staging: set[str] = set()
    # Allow a new development benchmark to register its ceiling before submitting,
    # including while this controller is waiting for an existing wave to settle.
    registry = root / "panel-concurrent-benchmarks.json"
    if registry.is_file():
        registered = read_json(registry)
        if not isinstance(registered, list) or any(
            not isinstance(name, str) or Path(name).name != name for name in registered
        ):
            raise ValueError("Invalid benchmark reservation registry")
        benchmarks += tuple((root / name).resolve() for name in registered)
    if len(benchmarks) > 7 or len(set(benchmarks)) != len(benchmarks):
        raise ValueError("Too many or duplicate benchmark reservations")
    for benchmark in benchmarks:
        if benchmark.parent != root:
            raise ValueError("Benchmark reservation outside the private root")
        ceiling = float(read_json(benchmark / "reservation.json")["gpu_max_usd"]) + 3
        if not 0 < ceiling <= 30:
            raise ValueError("Invalid benchmark ceiling")
        benchmark_ceiling += ceiling
        instance = cutoff_instance(benchmark)
        if instance is not None:
            allowed_ids.add(instance)
        stage = staging_instance(benchmark)
        if stage is not None:
            benchmark_staging.add(stage)
    training_ids, training_ceiling = concurrent_training(root)
    permitted_ids = allowed_ids | benchmark_staging | training_ids
    if permit_active_panel:
        permitted_ids.update(active_panel_instances(root, jobs))
    if permitted_ids:
        active_ids = set(
            aws(*query, "Reservations[].Instances[].InstanceId", "--output", "text").split()
        )
        active_ids.discard("None")
        if len(active_ids & allowed_ids) > 3 or not active_ids <= permitted_ids:
            raise ValueError("Outstanding EC2 allocations")
    elif aws(*query, "length(Reservations[].Instances[])", "--output", "text") != "0":
        raise ValueError("Outstanding EC2 allocations")
    end = dt.datetime.now(dt.UTC).date() + dt.timedelta(days=1)
    costs = json.loads(
        aws(
            "ce",
            "get-cost-and-usage",
            "--time-period",
            f"Start=2026-11-01,End={end}",
            "--granularity",
            "MONTHLY",
            "--metrics",
            "UnblendedCost",
            "--group-by",
            "Type=DIMENSION,Key=RECORD_TYPE",
        )
    )
    if not costs["ResultsByTime"] or costs.get("NextPageToken"):
        raise ValueError("Incomplete billing report")
    usage = sum(
        max(0.0, float(group["Metrics"]["UnblendedCost"]["Amount"]))
        for period in costs["ResultsByTime"]
        for group in period["Groups"]
    )
    # Reserve every panel ceiling again so delayed billing cannot create headroom.
    available = (
        5000
        - usage
        - 500
        - benchmark_ceiling
        - training_ceiling
        - sum(job["max_usd"] for job in jobs)
    )
    atomic_json(
        root / f"panel-budget-{len(jobs):03d}.json",
        dict(
            report=costs,
            usage=usage,
            available=available,
            concurrent_benchmark_ceiling=benchmark_ceiling,
            concurrent_training_ceiling=training_ceiling,
        ),
    )
    return available


def smaller_host_qualified(jobs: list) -> bool:
    """Use allocation timing only. Panel verifier outcomes play no role in dispatch."""
    samples = {host: [0, 0.0, 0] for host in L40S_HOST_TYPES}
    for job in jobs:
        host = job.get("instance_type", L40S_HOST_TYPES[0])
        if host not in samples or "result" not in job:
            continue
        rows = proof(Path(job["result"]["path"]), "diagnostics")["rows"]
        samples[host][0] += sum(row["tokens"] for row in rows)
        samples[host][1] += sum(row["timings"]["generation"] for row in rows)
        samples[host][2] += len(rows)
    historical, smaller = (samples[host] for host in L40S_HOST_TYPES)
    return (
        historical[1] > 0
        and smaller[1] > 0
        and smaller[2] >= 10
        and (smaller[0] / smaller[1]) >= 0.9 * (historical[0] / historical[1])
    )


def model_prefetch_helps(jobs: list) -> bool:
    """Repeat CPU prefetch only when GPU load time saved covers that extra stage."""
    if not any(job.get("prefetch_model") for job in jobs):
        return True
    previous = {}
    experiments = []
    for job in jobs:
        if "result" not in job:
            continue
        result = job["result"]
        run = Path(result["path"]).parent
        stem = f"{len(result['seconds']):03d}"
        folder = run / "progress"
        if not (folder / f"{stem}.json").is_file():
            continue
        timing = proof(folder, stem)
        key = job["expected"]["method"], job.get("instance_type", L40S_HOST_TYPES[0])
        load = timing["estimated_load_seconds"]
        if job.get("prefetch_model"):
            if timing.get("cpu_model_stage"):
                experiments.append((key, load, timing["cpu_model_stage"]["seconds"]))
        else:
            previous[key] = max(previous.get(key, 0), load)
    return any(previous.get(key, 0) - load >= staging for key, load, staging in experiments)


def remaining_spot_vcpus() -> int:
    types = json.loads(
        aws(
            "ec2",
            "describe-instances",
            "--filters",
            "Name=instance-lifecycle,Values=spot",
            "Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down",
            "--query",
            "Reservations[].Instances[].InstanceType",
            "--output",
            "json",
        )
    )
    capacity = int(
        float(
            aws(
                "service-quotas",
                "get-service-quota",
                "--service-code",
                "ec2",
                "--quota-code",
                "L-3819A6DF",
                "--query",
                "Quota.Value",
                "--output",
                "text",
            )
        )
    )
    if not types:
        return capacity
    details = json.loads(
        aws("ec2", "describe-instance-types", "--instance-types", *sorted(set(types)))
    )
    by_type = {
        row["InstanceType"]: row["VCpuInfo"]["DefaultVCpus"] for row in details["InstanceTypes"]
    }
    return capacity - sum(by_type[instance] for instance in types)


def refill_panel_slots(
    arms: list[str],
    pending: list[dict],
    spare_vcpus: int,
    unavailable: frozenset[str] = frozenset(),
    *,
    maximum: int = 4,
) -> list[tuple[str, str, str]]:
    occupied = Counter(job.get("availability_zone") for job in pending)
    zones = [zone for zone in SMALL_L40S_ZONES if zone not in unavailable]
    available = [zone for zone in zones if not occupied[zone]]
    if maximum > 4:
        # The three eligible zones each sustained two verified L40S allocations concurrently.
        available.extend(zone for zone in zones if zone != "us-east-1b" and occupied[zone] < 2)
        available.sort(key=lambda zone: zone == "us-east-1b")
    slots = max(0, min(maximum - len(pending), spare_vcpus // 8))
    return [
        (arms[index % len(arms)], L40S_HOST_TYPES[1], zone)
        for index, zone in enumerate(available[:slots])
    ]


def recent_capacity_rejections(jobs: list[dict], now: dt.datetime) -> frozenset[str]:
    return frozenset(
        retry["prior_zone"]
        for job in jobs
        if (retry := job.get("capacity_retry"))
        and retry["prior_gpu_allocations"] == 0
        and retry["prior_zone"] in SMALL_L40S_ZONES
        and now - dt.timedelta(minutes=240 if retry["prior_zone"] == "us-east-1b" else 30)
        <= dt.datetime.fromisoformat(retry["recorded_at"])
        <= now
    )


def run(
    root: Path,
    deadline: dt.datetime,
    pause_hash: str,
    benchmarks: tuple[Path, ...] = (),
    try_smaller_host: bool = False,
    seed: int = 2026,
    prefetch_model: bool = False,
    first_pair_slots: int = 6,
):
    ledger = root / "panel-dispatch.json"

    def for_seed(records):
        return [job for job in records if job["expected"]["training_seed"] == seed]

    initial = for_seed(read_json(ledger))
    if seed == 2026 and {
        row["expected"]["method"] for row in initial if row["start"] == 0 and row["stop"] == 20
    } != set(ARMS):
        raise ValueError("Both timing reservations are required")

    def allowed():
        return (
            dt.datetime.now(dt.UTC) < deadline
            and not (root / "stop-panel").exists()
            and file_hash(root / "aws-compute-paused") == pause_hash
        )

    maximum_slots = first_pair_slots if seed == 2026 else 6
    with concurrent.futures.ThreadPoolExecutor(max_workers=maximum_slots) as pool:
        workers = []
        while allowed():
            for worker in workers[:]:
                if worker.done():
                    worker.result()
                    workers.remove(worker)
            jobs = read_json(ledger)
            seed_jobs = for_seed(jobs)
            pending = [job for job in seed_jobs if "result" not in job]
            if len(workers) > len(pending):
                # A process can be just before reservation or just after settlement.
                time.sleep(10)
                continue
            settled = [job for job in seed_jobs if "result" in job]
            timing_ready = all(
                sum(
                    len(job["result"]["seconds"])
                    for job in settled
                    if job["expected"]["method"] == arm
                )
                >= 20
                for arm in ARMS
            )
            smaller_ready = try_smaller_host and smaller_host_qualified(jobs)
            refill = smaller_ready and timing_ready
            later_timing_slices = seed != 2026 and smaller_ready and not timing_ready
            if pending and (
                not (refill or later_timing_slices)
                or any(
                    cutoff_instance(
                        root / f"panel-b{seed}-{job['expected']['method']}-i{job['start']:03d}"
                    )
                    is None
                    for job in pending
                )
            ):
                time.sleep(60)
                continue
            coverage = verify_history(root, settled, seed)
            for job in pending:
                coverage[job["expected"]["method"]].update(range(job["start"], job["stop"]))
            arms = sorted(
                (arm for arm in ARMS if len(coverage[arm]) < 200),
                key=lambda arm: (len(coverage[arm]), arm),
            )
            if not arms:
                if pending:
                    time.sleep(60)
                    continue
                slices = [arg for job in seed_jobs for arg in ["--slice", job["result"]["path"]]]
                comparison = subprocess.check_output(
                    [
                        sys.executable,
                        str(ROOT / "scripts/summarize_independent_panel.py"),
                        "--compare",
                        "B",
                        "UG",
                        *slices,
                    ]
                )
                summary = json.loads(comparison)
                summary["accounting"] = [accounting(root, seed, arm) for arm in ARMS]
                summary["schedule"] = schedule_measurement(seed_jobs)
                atomic_json(root / f"panel-{seed}-summary.json", summary)
                return
            if (
                seed_jobs
                and any(len(c) < 20 for c in coverage.values())
                and not later_timing_slices
            ):
                raise ValueError("Review interrupted timing slices before scaling")
            trial = try_smaller_host and not any(
                job.get("instance_type") == L40S_HOST_TYPES[1] for job in jobs
            )
            trial_arm = arms[0] if trial else None
            staged_vcpus = staged_training_vcpus(root)
            spare_vcpus = remaining_spot_vcpus() - staged_vcpus
            if refill or later_timing_slices:
                history_file = root / "panel-spot-capacity-history.json"
                capacity_history = read_json(history_file) if history_file.is_file() else []
                eligible = arms
                if later_timing_slices:
                    waiting = {job["expected"]["method"] for job in pending}
                    eligible = [
                        arm for arm in arms if len(coverage[arm]) < 20 and arm not in waiting
                    ]
                jobs_to_submit = (
                    refill_panel_slots(
                        eligible,
                        pending,
                        spare_vcpus,
                        recent_capacity_rejections(
                            jobs + capacity_history, dt.datetime.now(dt.UTC)
                        ),
                        maximum=maximum_slots,
                    )
                    if eligible
                    else []
                )
                if later_timing_slices:
                    jobs_to_submit = jobs_to_submit[: len(eligible)]
            else:
                jobs_to_submit = [
                    (arm, L40S_HOST_TYPES[1] if arm == trial_arm else L40S_HOST_TYPES[0], None)
                    for arm in arms
                ]
            remaining_allocations = 80 - len(jobs)
            if remaining_allocations <= 0 and not pending:
                raise ValueError("Panel allocation limit reached")
            jobs_to_submit = jobs_to_submit[: max(0, remaining_allocations)]
            required_vcpus = sum(
                8 if host == L40S_HOST_TYPES[1] else 16 for _, host, _ in jobs_to_submit
            )
            if not jobs_to_submit or required_vcpus > spare_vcpus:
                time.sleep(60)
                continue
            remaining = headroom(root, jobs, benchmarks, permit_active_panel=bool(pending))
            if remaining < 19.15 * len(jobs_to_submit):
                raise ValueError("Insufficient panel headroom")
            use_prefetch = prefetch_model and model_prefetch_helps(jobs)

            def launch(job, remaining=remaining, trial_arm=trial_arm, use_prefetch=use_prefetch):
                arm, host, zone = job
                if allowed():
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "scripts/dispatch_panel.py"),
                            str(root),
                            str(seed),
                            arm,
                            "--instance-type",
                            host,
                            *(["--availability-zone", zone] if zone else []),
                            *(["--prefetch-model"] if use_prefetch and arm != trial_arm else []),
                            "--remaining-usd",
                            str(remaining),
                            "--runner",
                            str(ROOT / "scripts/panel_aws.py"),
                        ],
                        check=True,
                    )

            workers.extend(pool.submit(launch, job) for job in jobs_to_submit)
            time.sleep(15)
        for worker in workers:
            worker.result()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seed", type=int, choices=range(2026, 2030), default=2026)
    parser.add_argument(
        "--dispatch-until",
        type=dt.datetime.fromisoformat,
        required=True,
        help="UTC timestamp with offset",
    )
    parser.add_argument("--pause-sha256", required=True)
    parser.add_argument(
        "--benchmark",
        type=Path,
        action="append",
        default=[],
        help="Verified concurrent GPU benchmark reservation",
    )
    parser.add_argument("--try-smaller-host", action="store_true")
    parser.add_argument("--prefetch-model", action="store_true")
    parser.add_argument("--first-pair-slots", type=int, choices=(4, 5, 6), default=6)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(AWS_PROFILE="selfplay-research", AWS_REGION="us-east-1", AWS_PAGER="")
    with (args.root / "panel-follower.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(
            args.root.resolve(),
            args.dispatch_until,
            args.pause_sha256,
            tuple(path.resolve() for path in args.benchmark),
            args.try_smaller_host,
            args.seed,
            args.prefetch_model,
            args.first_pair_slots,
        )
