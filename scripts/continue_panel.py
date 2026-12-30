"""Schedule frozen evaluation slices for verified endpoint pairs."""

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
    WORKSHOP_TIMING_SEEDS,
    expected_identity,
    failure_without_attempts,
    proof,
    validate_rows,
)
from panel_accounting import accounting, launch_and_receipt, schedule_measurement
from panel_aws import aws, fetch_telemetry, on_demand_panel_rate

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
        if failure_without_attempts(root, job):
            continue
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


def aws_training_allocation(pointer: Path) -> bool:
    run = (pointer.parent / pointer.read_text().strip()).resolve()
    if run.parent != pointer.parent.resolve():
        raise ValueError("Training allocation receipt outside its reservation")
    job = run / "yale-job-id"
    if not job.is_file():
        return True
    job_id = job.read_text().strip()
    if (
        not re.fullmatch(r"online-b202[89]-UG-(first|s\d{3})", pointer.parent.name)
        or not re.fullmatch(r"[1-9][0-9]*", job_id)
        or run.name != f"yale-{job_id}"
        or (run / "launch.json").exists()
    ):
        raise ValueError("Invalid Yale training allocation receipt")
    return False


def concurrent_training(root: Path) -> tuple[set[str], float]:
    """Allow only the exact, bounded Phase III allocations declared by their launcher."""
    cells = training_reservations(root)
    if not cells:
        return set(), 0.0
    bound = read_json(root / "online-capped-allocation-plan.json")
    training = bound["training"]
    previous = sum(
        1
        for pointer in root.glob("online-b*-*/gpu-prepared")
        if pointer.parent not in cells and aws_training_allocation(pointer)
    )
    if previous + len(cells) > training["allocations_max"]:
        raise ValueError("Training reservation ceiling exceeded")
    ceiling = training["minutes_max"] * bound["spot_bid_ceiling_per_hour_usd"] / 60 + 3
    permitted = set()
    reserved_usd = 0.0
    for cell in cells:
        receipt = root / "t29" / "training-reservations" / f"{cell.name}.json"
        declared = ceiling
        if receipt.is_file():
            declared = float(read_json(receipt)["max_usd"])
            if not 0 < declared <= bound["approval_before_credits_usd"]:
                raise ValueError("Invalid scoped training reservation ceiling")
        reserved_usd += max(ceiling, declared)
        permitted.update(
            instance for instance in (cutoff_instance(cell), staging_instance(cell)) if instance
        )
    return permitted, reserved_usd


def active_panel_instances(root: Path, jobs: list, region: str = "us-east-1") -> set[str]:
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
        market_region = job.get("region", "us-east-1")
        if market_region not in ("us-east-1", "us-east-2"):
            raise ValueError("Unexpected panel allocation region")
        if market_region == region and (instance := cutoff_instance(cell)):
            permitted.add(instance)
        if region == "us-east-1" and (stage := staging_instance(cell)):
            permitted.add(stage)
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
    query = ["ec2", "describe-instances", "--filters", *project_filters]
    primary = [*query, "--region", "us-east-1", "--query"]
    benchmark_ceiling = 0.0
    allowed_ids: set[str] = set()
    benchmark_staging: set[str] = set()
    secondary_benchmarks: dict[str, set[str]] = {}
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
    if len(benchmarks) > 8 or len(set(benchmarks)) != len(benchmarks):
        raise ValueError("Too many or duplicate benchmark reservations")
    for benchmark in benchmarks:
        if benchmark.parent != root:
            raise ValueError("Benchmark reservation outside the private root")
        reservation = read_json(benchmark / "reservation.json")
        ceiling = float(reservation["gpu_max_usd"]) + 3
        if not 0 < ceiling <= 30:
            raise ValueError("Invalid benchmark ceiling")
        benchmark_ceiling += ceiling
        region = reservation.get("region", "us-east-1")
        if region not in ("us-east-1", "us-east-2"):
            raise ValueError("Unexpected region in the benchmark reservation")
        instance = cutoff_instance(benchmark)
        permitted_benchmarks = (
            allowed_ids if region == "us-east-1" else secondary_benchmarks.setdefault(region, set())
        )
        if instance is not None:
            permitted_benchmarks.add(instance)
        stage = staging_instance(benchmark)
        if stage is not None:
            benchmark_staging.add(stage)
    training_ids, training_ceiling = concurrent_training(root)
    permitted_ids = allowed_ids | benchmark_staging | training_ids
    if permit_active_panel:
        permitted_ids.update(active_panel_instances(root, jobs))
    active_benchmarks = 0
    if permitted_ids:
        active_ids = set(
            aws(*primary, "Reservations[].Instances[].InstanceId", "--output", "text").split()
        )
        active_ids.discard("None")
        if not active_ids <= permitted_ids:
            raise ValueError("Outstanding EC2 allocations")
        active_benchmarks += len(active_ids & allowed_ids)
    elif aws(*primary, "length(Reservations[].Instances[])", "--output", "text") != "0":
        raise ValueError("Outstanding EC2 allocations")
    secondary_regions = set(secondary_benchmarks)
    if permit_active_panel and any(job.get("region") == "us-east-2" for job in jobs):
        secondary_regions.add("us-east-2")
    for region in sorted(secondary_regions):
        region_benchmarks = secondary_benchmarks.get(region, set())
        permitted = region_benchmarks | (
            active_panel_instances(root, jobs, region) if permit_active_panel else set()
        )
        active_ids = set(
            aws(
                *query,
                "--region",
                region,
                "--query",
                "Reservations[].Instances[].InstanceId",
                "--output",
                "text",
            ).split()
        ) - {"None"}
        if not active_ids <= permitted:
            raise ValueError(f"Outstanding EC2 allocations in {region}")
        active_benchmarks += len(active_ids & region_benchmarks)
    if active_benchmarks > 4:
        raise ValueError("Outstanding EC2 allocations exceed the benchmark limit")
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
        if (
            host not in samples
            or "result" not in job
            or job["result"].get("bootstrap_failed")
            or job["result"].get("spot_interrupted_without_attempts")
        ):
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
        if (
            "result" not in job
            or job["result"].get("bootstrap_failed")
            or job["result"].get("spot_interrupted_without_attempts")
        ):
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
    return remaining_panel_vcpus("spot")


def remaining_panel_vcpus(market: str, *, region: str = "us-east-1") -> int:
    on_demand = market == "on-demand"
    types = json.loads(
        aws(
            "ec2",
            "describe-instances",
            "--region",
            region,
            "--filters",
            *(
                ["Name=instance-type,Values=g*,vt*"]
                if on_demand
                else ["Name=instance-lifecycle,Values=spot"]
            ),
            "Name=instance-state-name,Values=pending,running,stopping,stopped,shutting-down",
            "--query",
            (
                "Reservations[].Instances[?InstanceLifecycle==null].InstanceType[]"
                if on_demand
                else "Reservations[].Instances[].InstanceType"
            ),
            "--output",
            "json",
        )
    )
    capacity = int(
        float(
            aws(
                "service-quotas",
                "get-service-quota",
                "--region",
                region,
                "--service-code",
                "ec2",
                "--quota-code",
                "L-DB2E81BA" if on_demand else "L-3819A6DF",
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
        aws(
            "ec2",
            "describe-instance-types",
            "--region",
            region,
            "--instance-types",
            *sorted(set(types)),
        )
    )
    by_type = {
        row["InstanceType"]: row["VCpuInfo"]["DefaultVCpus"] for row in details["InstanceTypes"]
    }
    return capacity - sum(by_type[instance] for instance in types)


def refill_panel_slots[SlotTarget](
    arms: list[SlotTarget],
    pending: list[dict],
    spare_vcpus: int,
    unavailable: frozenset[str] = frozenset(),
    *,
    maximum: int = 4,
) -> list[tuple[SlotTarget, str, str]]:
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
    unavailable: dict[str, dt.datetime] = {}
    for job in jobs:
        retry = job.get("capacity_retry")
        if (
            not retry
            or retry["prior_gpu_allocations"]
            or retry["prior_zone"] not in SMALL_L40S_ZONES
        ):
            continue
        zone = retry["prior_zone"]
        default_minutes = 240 if zone == "us-east-1b" else 30
        minutes = min(240, max(default_minutes, retry.get("cooldown_minutes", 0)))
        recorded = dt.datetime.fromisoformat(retry["recorded_at"])
        if now - dt.timedelta(minutes=minutes) <= recorded <= now:
            unavailable[zone] = max(recorded, unavailable.get(zone, recorded))
    for job in jobs:
        zone = job.get("availability_zone")
        result = job.get("result", {})
        if (
            zone not in unavailable
            or job.get("instance_type") != L40S_HOST_TYPES[1]
            or not result.get("seconds")
            or result.get("bootstrap_failed")
        ):
            continue
        path = Path(result["path"])
        if read_json(path.parent / "ec2-final-state.json")["State"] != "terminated":
            continue
        _, released = launch_and_receipt(path)
        if unavailable[zone] < released <= now:
            del unavailable[zone]
    return frozenset(unavailable)


def publish_summary(root: Path, seed: int, jobs: list) -> None:
    slices = [
        arg
        for job in jobs
        if not failure_without_attempts(root, job)
        for arg in ("--slice", job["result"]["path"])
    ]
    summary = json.loads(
        subprocess.check_output(
            [
                sys.executable,
                str(ROOT / "scripts/summarize_independent_panel.py"),
                "--compare",
                *ARMS,
                *slices,
            ]
        )
    )
    summary["accounting"] = [accounting(root, seed, arm) for arm in ARMS]
    summary["schedule"] = schedule_measurement(jobs)
    atomic_json(root / f"panel-{seed}-summary.json", summary)


def run(
    root: Path,
    deadline: dt.datetime,
    pause_hash: str,
    benchmarks: tuple[Path, ...] = (),
    try_smaller_host: bool = False,
    seed: int = 2026,
    prefetch_model: bool = False,
    first_pair_slots: int = 6,
    *,
    workshop_pairs: bool = False,
    on_demand_slots: int = 0,
    workshop_spot_slots: int = 6,
    on_demand_region: str = "us-east-1",
):
    ledger = root / "panel-dispatch.json"
    seeds = (2027, 2028, 2029) if workshop_pairs else (seed,)
    if workshop_pairs and not try_smaller_host:
        raise ValueError("The workshop pool uses qualified smaller hosts")
    if seeds == (2026,) and {
        job["expected"]["method"]
        for job in read_json(ledger)
        if job["expected"]["training_seed"] == 2026 and job["start"] == 0 and job["stop"] == 20
    } != set(ARMS):
        raise ValueError("Both timing reservations are required")
    if on_demand_slots and (not workshop_pairs or not 1 <= on_demand_slots <= 10):
        raise ValueError("On-demand capacity is scoped to the workshop pool")
    if on_demand_region != "us-east-1" and (on_demand_region != "us-east-2" or not on_demand_slots):
        raise ValueError("The second region requires on-demand workshop capacity")
    if not 0 <= workshop_spot_slots <= 6 or (
        workshop_spot_slots != 6
        and (not workshop_pairs or not workshop_spot_slots + on_demand_slots)
    ):
        raise ValueError("Invalid workshop Spot slot limit")
    on_demand_rate = on_demand_panel_rate(on_demand_region) if on_demand_slots else None

    def allowed():
        return (
            dt.datetime.now(dt.UTC) < deadline
            and not (root / "stop-panel").exists()
            and file_hash(root / "aws-compute-paused") == pause_hash
        )

    maximum_slots = first_pair_slots if seeds == (2026,) else workshop_spot_slots
    completed = set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=maximum_slots + on_demand_slots) as pool:
        workers = []
        while allowed():
            for worker in workers[:]:
                if worker.done():
                    worker.result()
                    workers.remove(worker)
            jobs = read_json(ledger)
            pairs = {}
            for pair_seed in seeds:
                if pair_seed in completed:
                    continue
                pair = [job for job in jobs if job["expected"]["training_seed"] == pair_seed]
                if (
                    not workshop_pairs
                    or pair
                    or all((root / f"online-b{pair_seed}-{arm}-endpoint").is_file() for arm in ARMS)
                ):
                    pairs[pair_seed] = pair
            if not pairs:
                time.sleep(45)
                continue
            pending = [job for pair in pairs.values() for job in pair if "result" not in job]
            if len(workers) > len(pending):
                # A process can be just before reservation or just after settlement.
                time.sleep(10)
                continue
            smaller_ready = try_smaller_host and smaller_host_qualified(jobs)
            timing = []
            refill = []
            standard = []
            early_refill = set()
            references_ready = workshop_pairs and all(
                (root / f"panel-{seed}-summary.json").is_file() for seed in WORKSHOP_TIMING_SEEDS
            )
            for pair_seed, pair in pairs.items():
                active = [job for job in pair if "result" not in job]
                settled = [job for job in pair if "result" in job]
                coverage = verify_history(root, settled, pair_seed)
                timing_ready = all(len(coverage[arm]) >= 20 for arm in ARMS)
                trial = pair_seed != 2026 and smaller_ready and not timing_ready
                if active and not (smaller_ready and (timing_ready or trial)):
                    continue
                for job in active:
                    coverage[job["expected"]["method"]].update(range(job["start"], job["stop"]))
                arms = sorted(
                    (arm for arm in ARMS if len(coverage[arm]) < 200),
                    key=lambda arm: (len(coverage[arm]), arm),
                )
                if not arms:
                    if not active:
                        publish_summary(root, pair_seed, pair)
                        completed.add(pair_seed)
                    continue
                if pair and any(len(offsets) < 20 for offsets in coverage.values()) and not trial:
                    raise ValueError("Review interrupted timing slices before scaling")
                if trial:
                    waiting = {job["expected"]["method"] for job in active}
                    timing.extend(
                        (pair_seed, arm)
                        for arm in arms
                        if len(coverage[arm]) < 20 and arm not in waiting
                    )
                    if references_ready and pair_seed not in WORKSHOP_TIMING_SEEDS:
                        initial = {
                            job["expected"]["method"]
                            for job in active
                            if job["start"] == 0 and job["stop"] == 20
                        }
                        candidates = [(pair_seed, arm) for arm in arms if arm in initial]
                        refill.extend(candidates)
                        early_refill.update(candidates)
                elif smaller_ready and timing_ready:
                    refill.extend((pair_seed, arm) for arm in arms)
                else:
                    standard.extend((pair_seed, arm) for arm in arms)

            if len(completed) == len(seeds):
                return
            if not (timing or refill or standard):
                time.sleep(60)
                continue
            if workshop_pairs and standard:
                raise ValueError("The workshop pool requires previously qualified smaller hosts")
            if pending and any(
                cutoff_instance(
                    root
                    / (
                        f"panel-b{job['expected']['training_seed']}-{job['expected']['method']}"
                        f"-i{job['start']:03d}"
                    )
                )
                is None
                for job in pending
            ):
                time.sleep(60)
                continue

            staged_vcpus = staged_training_vcpus(root)
            spare_vcpus = remaining_spot_vcpus() - staged_vcpus
            trial_target = (
                standard[0]
                if standard
                and try_smaller_host
                and not any(job.get("instance_type") == L40S_HOST_TYPES[1] for job in jobs)
                else None
            )
            if smaller_ready and (timing or refill):
                history = root / "panel-spot-capacity-history.json"
                rejections = read_json(history) if history.is_file() else []
                candidates = timing + refill * (maximum_slots + on_demand_slots)
                spot_pending = [job for job in pending if job.get("market", "spot") == "spot"]
                spot_jobs = refill_panel_slots(
                    candidates,
                    spot_pending,
                    spare_vcpus,
                    recent_capacity_rejections(jobs + rejections, dt.datetime.now(dt.UTC)),
                    maximum=maximum_slots,
                )[: len(candidates)]
                jobs_to_submit = [(target, host, zone, None) for target, host, zone in spot_jobs]
                unassigned = candidates[len(spot_jobs) :]
                if on_demand_slots and unassigned:
                    on_demand_pending = [job for job in pending if job.get("market") == "on-demand"]
                    on_demand_jobs = refill_panel_slots(
                        unassigned,
                        on_demand_pending,
                        remaining_panel_vcpus("on-demand", region=on_demand_region),
                        maximum=on_demand_slots,
                    )[: len(unassigned)]
                    jobs_to_submit.extend(
                        (target, host, zone, on_demand_rate)
                        for target, host, zone in on_demand_jobs
                    )
            else:
                jobs_to_submit = [
                    (
                        target,
                        L40S_HOST_TYPES[1] if target == trial_target else L40S_HOST_TYPES[0],
                        None,
                        None,
                    )
                    for target in standard
                ]
            remaining_allocations = 80 - len(jobs)
            if remaining_allocations <= 0 and not pending:
                raise ValueError("Panel allocation limit reached")
            jobs_to_submit = jobs_to_submit[: max(0, remaining_allocations)]
            required_vcpus = sum(
                8 if host == L40S_HOST_TYPES[1] else 16
                for _, host, _, rate in jobs_to_submit
                if rate is None
            )
            if not jobs_to_submit or required_vcpus > max(0, spare_vcpus):
                time.sleep(60)
                continue
            remaining = headroom(root, jobs, benchmarks, permit_active_panel=bool(pending))
            if remaining < 19.15 * len(jobs_to_submit):
                raise ValueError("Insufficient panel headroom")
            use_prefetch = prefetch_model and model_prefetch_helps(jobs)

            def launch(
                job,
                remaining=remaining,
                trial_target=trial_target,
                use_prefetch=use_prefetch,
                early_refill=early_refill,
            ):
                target, host, zone, rate = job
                pair_seed, arm = target
                if allowed():
                    subprocess.run(
                        [
                            sys.executable,
                            str(ROOT / "scripts/dispatch_panel.py"),
                            str(root),
                            str(pair_seed),
                            arm,
                            "--instance-type",
                            host,
                            *(["--availability-zone", zone] if zone else []),
                            *(
                                ["--prefetch-model"]
                                if use_prefetch and target != trial_target
                                else []
                            ),
                            *(
                                ["--reuse-completed-workshop-timing"]
                                if target in early_refill
                                else []
                            ),
                            *(
                                ["--on-demand-rate", str(rate), "--region", on_demand_region]
                                if rate is not None
                                else []
                            ),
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
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument("--seed", type=int, choices=range(2026, 2030), default=2026)
    cohort.add_argument(
        "--workshop-pairs",
        action="store_true",
        help="Share evaluation slots across ready pairs for training seeds 2027–2029",
    )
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
    parser.add_argument("--on-demand-slots", type=int, choices=range(11), default=0)
    parser.add_argument("--workshop-spot-slots", type=int, choices=range(7), default=6)
    parser.add_argument(
        "--on-demand-region", choices=("us-east-1", "us-east-2"), default="us-east-1"
    )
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
            workshop_pairs=args.workshop_pairs,
            on_demand_slots=args.on_demand_slots,
            workshop_spot_slots=args.workshop_spot_slots,
            on_demand_region=args.on_demand_region,
        )
