"""Reserve disjoint, recoverable work for verified pairs on the frozen panel."""

from __future__ import annotations

import argparse
import base64
import fcntl
import json
import math
import os
import re
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task24 import evaluation_seed

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = ROOT / "configs/portable-online-matched-v1.json"
EVALUATOR = ROOT / "scripts/evaluate_independent_panel.py"
ARMS = ("B", "UG")
L40S_HOST_TYPES = ("g6e.4xlarge", "g6e.2xlarge")
SMALL_L40S_ZONES = ("us-east-1d", "us-east-1c", "us-east-1a", "us-east-1b")
WORKSHOP_TIMING_SEEDS = (2026, 2029)


def validate_limits(
    workload: int, worker: int, partition: int, supervisor: int, cutoff: int
) -> None:
    if not (
        0 < workload
        and workload + 5 <= worker <= partition
        and workload + 10 <= supervisor
        and max(worker, supervisor + 6) + 22 <= cutoff <= 323
    ):
        raise ValueError("Unsafe workload, worker, partition or shutdown deadline")


def proof(directory: Path, stem: str) -> dict:
    data = directory / f"{stem}.json"
    receipt = read_json(directory / f"{stem}-proof.json")
    if (
        receipt.get("VersionId") in (None, "", "null")
        or receipt.get("ServerSideEncryption") != "AES256"
        or receipt.get("ChecksumSHA256")
        != base64.b64encode(bytes.fromhex(file_hash(data))).decode()
    ):
        raise ValueError(f"Invalid version or checksum for {stem}")
    return read_json(data)


def terminal_panel_cleanup(root: Path, path: Path) -> None:
    run = path.parent
    if (
        not path.is_relative_to(root)
        or not (run / "cleaned-at").is_file()
        or not (run / "cutoff-cleaned").is_file()
        or read_json(run / "ec2-final-state.json")["State"] != "terminated"
        or any(
            (run / file).read_text().strip() != "0"
            for file in ("stage-volume-count", "attached-volume-count")
        )
    ):
        raise ValueError("Reconcile termination, disks and uploads first")


def terminal_panel_status(root: Path, path: Path) -> dict:
    terminal_panel_cleanup(root, path)
    status = proof(path, "status")
    if status["artifact_upload_failed"]:
        raise ValueError("Reconcile the panel artifact uploads first")
    return status


def bootstrap_failure(root: Path, job: dict) -> bool:
    result = job.get("result", {})
    if not result.get("bootstrap_failed"):
        return False
    path = Path(result["path"])
    status = terminal_panel_status(root, path)
    identity = read_json(path.parent / "identity.json")
    remote = read_json(path.parent / "bootstrap-zero-attempts.json")
    expected = job["expected"]
    prefix = (
        f"research/diagnostics/selfplay-panel-b{expected['training_seed']}-"
        f"{expected['method'].lower()}-i{job['start']:03d}-"
    )
    if (
        (status["phase"], status["exit_code"]) != ("bootstrap", 100)
        or not re.fullmatch(re.escape(prefix) + r"\d{14}", identity["prefix"])
        or remote
        != {
            "bucket": identity["bucket"],
            "key": f"{identity['prefix']}/status.json",
            "version": read_json(path / "status-proof.json")["VersionId"],
        }
        or result["seconds"]
        or file_hash(path / "status.json") != result["sha256"]
    ):
        raise ValueError("Unverified zero-attempt bootstrap failure")
    return True


def record_bootstrap_failure(root: Path, path: Path, records: list, expected: dict) -> None:
    from archive_online_traces import s3

    status = terminal_panel_status(root, path)
    if (status["phase"], status["exit_code"]) != ("bootstrap", 100):
        raise ValueError("Unexpected bootstrap exit")
    identity = read_json(path.parent / "identity.json")
    prefix = identity["prefix"]
    version = read_json(path / "status-proof.json")["VersionId"]
    listing = s3(
        "list-object-versions",
        "--bucket",
        identity["bucket"],
        "--prefix",
        f"{prefix}/",
        "--no-paginate",
        timeout=30,
    )
    key = f"{prefix}/status.json"
    if (
        listing["IsTruncated"]
        or listing.get("DeleteMarkers")
        or [(row["Key"], row["VersionId"]) for row in listing.get("Versions", [])]
        != [(key, version)]
    ):
        raise ValueError("The bootstrap failure has additional remote evidence")
    (job,) = [
        row
        for row in records
        if row["expected"] == expected
        and "result" not in row
        and re.fullmatch(
            rf"research/diagnostics/selfplay-panel-b{expected['training_seed']}-"
            rf"{expected['method'].lower()}-i{row['start']:03d}-\d{{14}}",
            prefix,
        )
    ]
    atomic_json(
        path.parent / "bootstrap-zero-attempts.json",
        {
            "bucket": identity["bucket"],
            "key": key,
            "version": version,
        },
    )
    job["result"] = dict(
        path=str(path), sha256=file_hash(path / "status.json"), seconds=[], bootstrap_failed=True
    )
    bootstrap_failure(root, job)


def spot_interrupted_without_attempts(root: Path, job: dict) -> bool:
    result = job.get("result", {})
    if not result.get("spot_interrupted_without_attempts"):
        return False
    path = Path(result["path"])
    terminal_panel_cleanup(root, path)
    receipt = path.parent / "spot-zero-attempts.json"
    data = read_json(receipt)
    identity = read_json(path.parent / "identity.json")
    (launch,) = read_json(path.parent / "launch.json")["Instances"]
    expected = job["expected"]
    prefix = (
        f"research/diagnostics/selfplay-panel-b{expected['training_seed']}-"
        f"{expected['method'].lower()}-i{job['start']:03d}-"
    )
    if (
        result["seconds"]
        or file_hash(receipt) != result["sha256"]
        or data["bucket"] != identity["bucket"]
        or data["prefix"] != identity["prefix"]
        or data["instance"] != launch["InstanceId"]
        or data["spot_request"] != launch["SpotInstanceRequestId"]
        or data["reason"] != "Server.SpotInstanceTermination"
        or not re.fullmatch(re.escape(prefix) + r"\d{14}", data["prefix"])
        or datetime.fromisoformat(data["ended_at"]) <= datetime.fromisoformat(launch["LaunchTime"])
    ):
        raise ValueError("Unverified zero-attempt Spot interruption")
    return True


def failure_without_attempts(root: Path, job: dict) -> bool:
    return bootstrap_failure(root, job) or spot_interrupted_without_attempts(root, job)


def record_empty_spot_interruption(root: Path, path: Path, records: list, expected: dict) -> None:
    from archive_online_traces import s3
    from panel_aws import aws

    terminal_panel_cleanup(root, path)
    run = path.parent
    identity = read_json(run / "identity.json")
    (launch,) = read_json(run / "launch.json")["Instances"]
    instance_id = launch["InstanceId"]
    prefix = identity["prefix"]
    (job,) = [
        row
        for row in records
        if row["expected"] == expected
        and "result" not in row
        and re.fullmatch(
            rf"research/diagnostics/selfplay-panel-b{expected['training_seed']}-"
            rf"{expected['method'].lower()}-i{row['start']:03d}-\d{{14}}",
            prefix,
        )
    ]
    instance = json.loads(
        aws(
            "ec2",
            "describe-instances",
            "--instance-ids",
            instance_id,
            "--query",
            "Reservations[0].Instances[0]",
            "--output",
            "json",
        )
    )
    reason = instance.get("StateReason", {}).get("Code")
    transition = re.fullmatch(
        r"Service initiated \(([^)]+) GMT\)", instance["StateTransitionReason"]
    )
    if (
        instance["InstanceId"] != instance_id
        or instance["State"]["Name"] != "terminated"
        or instance["SpotInstanceRequestId"] != launch["SpotInstanceRequestId"]
        or reason != "Server.SpotInstanceTermination"
        or transition is None
    ):
        raise ValueError("Expected a terminal AWS Spot interruption")
    listing = s3(
        "list-object-versions",
        "--bucket",
        identity["bucket"],
        "--prefix",
        f"{prefix}/",
        "--no-paginate",
        timeout=30,
    )
    if listing["IsTruncated"] or listing.get("DeleteMarkers") or listing.get("Versions"):
        raise ValueError("The interrupted Spot worker has remote evidence requiring reconciliation")
    ended = datetime.strptime(transition[1], "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
    receipt = run / "spot-zero-attempts.json"
    atomic_json(
        receipt,
        dict(
            bucket=identity["bucket"],
            instance=instance_id,
            prefix=prefix,
            reason=reason,
            ended_at=ended.isoformat(),
            spot_request=launch["SpotInstanceRequestId"],
        ),
    )
    job["result"] = dict(
        path=str(path),
        sha256=file_hash(receipt),
        seconds=[],
        spot_interrupted_without_attempts=True,
    )
    spot_interrupted_without_attempts(root, job)


def endpoint(root: Path, seed: int, arm: str) -> dict:
    path = Path((root / f"online-b{seed}-{arm}-endpoint").read_text().strip()).resolve(strict=True)
    if (
        not path.is_relative_to(root.resolve())
        or not (path.parents[1] / "verified-and-cleaned").is_file()
    ):
        raise ValueError("Unverified endpoint")
    status = proof(path.parent, "status")
    frozen = proof(path.parent, "frozen")
    report = proof(path.parent, "diagnostics")
    execution = frozen["study_identity"]["execution"]
    if (
        status["phase"] != "completed"
        or status["exit_code"]
        or status["artifact_upload_failed"]
        or report["identity"] != digest(frozen)
        or not report["complete"]
        or report["episodes"] != 512
        or (frozen["seed"], frozen["method"]) != (seed, arm)
        or execution["objective"] != arm
        or execution["online_protocol_sha256"] != file_hash(PROTOCOL)
        or report["marker_sha256"] != report["durable_checkpoint"]["checkpoint_marker_sha256"]
    ):
        raise ValueError("Unverified endpoint identity")
    return {
        "checkpoint_sha256": report["marker_sha256"],
        "manifest": execution["anchor"],
        "method": arm,
        "training_seed": seed,
        "checkpoint_episodes": 512,
    }


def p95_latency(latencies: list[float]) -> float:
    if not latencies or any(not math.isfinite(value) or value <= 0 for value in latencies):
        raise ValueError("Invalid task timing")
    return sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1]


def workshop_timing_reference(records: list, expected: dict) -> dict | None:
    """Take the slower p95 from two completed panels on the same host and evaluator."""
    checkpoint_fields = {"training_seed", "checkpoint_sha256", "manifest"}
    evaluator = {key: value for key, value in expected.items() if key not in checkpoint_fields}
    timings: dict[int, list[float]] = {seed: [] for seed in WORKSHOP_TIMING_SEEDS}
    for record in records:
        identity = record["expected"]
        seed = identity["training_seed"]
        result = record.get("result", {})
        if (
            seed not in timings
            or record.get("instance_type") != L40S_HOST_TYPES[1]
            or not result.get("seconds")
            or {key: value for key, value in identity.items() if key not in checkpoint_fields}
            != evaluator
        ):
            continue
        rows = proof(Path(result["path"]), "diagnostics")["rows"]
        durations = [row["wall_seconds"] for row in rows]
        if durations != result["seconds"]:
            raise ValueError("Reference timing differs from its verified receipt")
        timings[seed].extend(durations)
    if any(len(durations) < 20 for durations in timings.values()):
        return None
    return {
        "training_seeds": list(timings),
        "p95_seconds": max(p95_latency(durations) for durations in timings.values()),
    }


def next_slice(
    completed: set[int], pending: set[int], latencies: list[float], seconds: int
) -> tuple[int, int] | None:
    free = set(range(200)) - completed - pending
    if not free:
        return None
    start = min(free)
    if not latencies:
        count = 20
    else:
        count = min(200, int((seconds - 600) / (p95_latency(latencies) * 1.15)))
        if count < 1:
            raise ValueError("Insufficient wall time for another attempt")
    stop = start
    while stop in free and stop - start < count:
        stop += 1
    return start, stop


def validate_rows(
    frozen: dict, report: dict, expected: dict, panel: list, start: int, stop: int
) -> list:
    ident = frozen["identity"]
    rows = report["rows"]
    if (
        not 0 <= start < stop <= 200
        or (frozen["start"], frozen["stop"]) != (start, stop)
        or not expected.items() <= ident.items()
        or report["identity"] != digest(frozen)
        or frozen["tasks"] != [item["task"]["task_id"] for item in panel[start:stop]]
        or len(rows) > stop - start
        or report["completed"] is not (len(rows) == stop - start)
    ):
        raise ValueError("Mismatched identity or coverage")
    for offset, row in enumerate(rows, start):
        record = panel[offset]
        task = record["task"]
        seed = evaluation_seed(ident["training_seed"], 36001, task["split"], task["task_id"])
        if (
            (row["task"], row["family"], row["source"], row["seed"])
            != (task["task_id"], task["parent_id"], record["oracle"]["provenance"]["source"], seed)
            or not isinstance(row["success"], bool)
            or not 0 < row["wall_seconds"] < math.inf
        ):
            raise ValueError("Corrupt or missing panel offset")
    return rows


def reserve(
    records: list,
    expected: dict,
    remaining: float,
    minutes: int = 323,
    *,
    instance_type: str = L40S_HOST_TYPES[0],
    prefetch_model: bool = False,
    availability_zone: str | None = None,
    timing_reference: dict | None = None,
    on_demand_rate: float | None = None,
    region: str = "us-east-1",
) -> dict | None:
    if instance_type not in L40S_HOST_TYPES:
        raise ValueError("Unsupported L40S host type")
    if availability_zone is not None and (
        instance_type != L40S_HOST_TYPES[1] or availability_zone not in SMALL_L40S_ZONES
    ):
        raise ValueError("Unsupported smaller-host zone")
    if on_demand_rate is not None and (availability_zone is None or not 0 < on_demand_rate <= 3):
        raise ValueError("On-demand panels require a reserved smaller-host zone and rate")
    if region != "us-east-1" and (
        region != "us-east-2"
        or expected["training_seed"] not in (2027, 2028)
        or availability_zone is None
    ):
        raise ValueError("The second region requires a bounded workshop reservation")
    if (
        minutes != 323
        or len(records) >= 80
        or not math.isfinite(remaining)
        or remaining < minutes * 3 / 60 + 3
    ):
        raise ValueError("Panel budget exhausted")
    completed: set[int] = set()
    pending: set[int] = set()
    latency = []
    for record in records:
        if (record["expected"]["method"], record["expected"]["training_seed"]) != (
            expected["method"],
            expected["training_seed"],
        ):
            continue
        if record["expected"] != expected:
            raise ValueError("Incompatible endpoint or runtime")
        offsets = set(range(record["start"], record["stop"]))
        if "result" in record:
            times = record["result"]["seconds"]
            if len(times) > len(offsets):
                raise ValueError("Out-of-range results")
            offsets = set(range(record["start"], record["start"] + len(times)))
            latency.extend(times)
        if offsets & (completed | pending):
            raise ValueError("Panel slices overlap")
        (completed if "result" in record else pending).update(offsets)
    use_reference = bool(pending and not completed)
    if use_reference:
        if (
            timing_reference is None
            or instance_type != L40S_HOST_TYPES[1]
            or not set(range(20)) <= pending
        ):
            return None
        latency = [timing_reference["p95_seconds"]]
    span = next_slice(completed, pending, latency, 275 * 60)
    if not span:
        return None
    start, stop = span
    job = dict(
        expected=expected,
        start=start,
        stop=stop,
        max_usd=minutes * 3 / 60 + 3,
        instance_type=instance_type,
        prefetch_model=prefetch_model,
    )
    if availability_zone is not None:
        job["availability_zone"] = availability_zone
    if use_reference:
        job["timing_reference"] = timing_reference
    if on_demand_rate is not None:
        job.update(
            market="on-demand", quoted_hourly_usd=on_demand_rate, placement="provider-selected"
        )
    if region != "us-east-1":
        job.update(region=region, placement="provider-selected")
    records.append(job)
    return job


def expected_identity(root: Path, seed: int, arm: str) -> dict:
    pair = {a: endpoint(root, seed, a) for a in ARMS}
    if pair["B"]["manifest"] != pair["UG"]["manifest"]:
        raise ValueError("Mismatched anchor")
    panel = root / "independent-panel-frozen-v2/panel.json"
    directory = root / "independent-panel-portable-qualification-v2"
    qual = directory / (directory / "cpu-pending").read_text().strip() / "results"
    evidence = proof(qual, "diagnostics")
    if (
        evidence["panel_sha256"] != file_hash(panel)
        or len(evidence["passes"]) != 200
        or not all(evidence["passes"].values())
    ):
        raise ValueError("Unqualified panel")
    payload = root / f"online-b{seed}-{arm}-first" / "transfer-payload"
    frozen = read_json(
        Path((root / f"online-b{seed}-{arm}-endpoint").read_text().strip()).with_name("frozen.json")
    )
    execution = frozen["study_identity"]["execution"]
    runtime = {
        key: execution[key]
        for key in (
            "model",
            "device",
            "packages",
            "worker_image",
            "image",
            "model_revision",
            "tokenizer_revision",
            "code",
            "legacy_dependencies",
        )
    }
    if (
        runtime["device"] != "NVIDIA L40S"
        or read_json(payload / "task21-main.json")["precision"] != "float32"
    ):
        raise ValueError("Expected the qualified L40S FP32 runtime")
    return pair[arm] | dict(
        panel_sha256=file_hash(panel),
        qualification_sha256=file_hash(qual / "diagnostics.json"),
        inference_seed=36001,
        online_protocol_sha256=file_hash(PROTOCOL),
        source_sha256=file_hash(EVALUATOR),
        runtime=runtime,
        budget=read_json(payload / "task21-main.json")["episode"],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=range(2026, 2030))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--remaining-usd", type=float)
    parser.add_argument("--prefetch-model", action="store_true")
    parser.add_argument("--reuse-completed-workshop-timing", action="store_true")
    parser.add_argument("--on-demand-rate", type=float)
    parser.add_argument("--region", choices=("us-east-1", "us-east-2"), default="us-east-1")
    parser.add_argument("--instance-type", choices=L40S_HOST_TYPES, default=L40S_HOST_TYPES[0])
    parser.add_argument("--availability-zone", choices=SMALL_L40S_ZONES)
    parser.add_argument(
        "--runner", type=Path, help="Approved site wrapper receiving a single immutable reservation"
    )
    settlement = parser.add_mutually_exclusive_group()
    settlement.add_argument("--settle", type=Path, help="Terminal verified slice results directory")
    settlement.add_argument("--settle-bootstrap-failure", type=Path)
    settlement.add_argument("--settle-empty-spot", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    root = args.root.resolve()
    expected = expected_identity(root, args.seed, args.arm)
    ledger = root / "panel-dispatch.json"
    validate_limits(275, 290, 300, 295, 323)
    with (root / "panel-dispatch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = read_json(ledger) if ledger.exists() else []
        if args.settle_bootstrap_failure:
            record_bootstrap_failure(
                root, args.settle_bootstrap_failure.resolve(strict=True), records, expected
            )
            atomic_json(ledger, records)
            print("Reconciled a zero-attempt bootstrap allocation")
            return
        if args.settle_empty_spot:
            record_empty_spot_interruption(
                root, args.settle_empty_spot.resolve(strict=True), records, expected
            )
            atomic_json(ledger, records)
            print("Reconciled a Spot interruption before any evaluation attempts")
            return
        if args.settle:
            path = args.settle.resolve(strict=True)
            status = terminal_panel_status(root, path)
            frozen = proof(path, "frozen")
            report = proof(path, "diagnostics")
            (job,) = [
                r
                for r in records
                if r["expected"] == expected and "result" not in r and r["start"] == frozen["start"]
            ]
            rows = validate_rows(
                frozen,
                report,
                expected,
                read_json(root / "independent-panel-frozen-v2/panel.json")["records"],
                job["start"],
                job["stop"],
            )
            if not rows or (status["phase"], status["exit_code"]) not in (
                ("completed", 0),
                ("workload", 124),
            ):
                raise ValueError("Reconcile the interrupted worker before retrying")
            if status["phase"] == "completed" and not report["completed"]:
                raise ValueError("Premature completed receipt")
            job["result"] = dict(
                path=str(path),
                sha256=file_hash(path / "diagnostics.json"),
                seconds=[row["wall_seconds"] for row in rows],
            )
            atomic_json(ledger, records)
            print("Verified offsets", job["start"], job["start"] + len(rows))
            return
        if args.remaining_usd is None or not 0 <= args.remaining_usd <= 5000:
            parser.error("Supply reconciled pre-credit headroom")
        for record in records:
            if "result" in record:
                if failure_without_attempts(root, record):
                    continue
                result = record["result"]
                if file_hash(Path(result["path"]) / "diagnostics.json") != result["sha256"]:
                    raise ValueError("Settled results changed")
        pending = sum(r["max_usd"] for r in records if "result" not in r)
        timing_reference = None
        if args.reuse_completed_workshop_timing:
            if (
                args.seed in WORKSHOP_TIMING_SEEDS
                or args.instance_type != L40S_HOST_TYPES[1]
                or not all(
                    (root / f"panel-{seed}-summary.json").is_file()
                    for seed in WORKSHOP_TIMING_SEEDS
                )
            ):
                parser.error(
                    "Workshop timing reuse requires two completed reference panels and the smaller host"
                )
            timing_reference = workshop_timing_reference(records, expected)
        job = reserve(
            records,
            expected,
            args.remaining_usd - pending,
            instance_type=args.instance_type,
            prefetch_model=args.prefetch_model,
            availability_zone=args.availability_zone,
            timing_reference=timing_reference,
            on_demand_rate=args.on_demand_rate,
            region=args.region,
        )
        if job is None:
            print("No unreserved work")
            return
        print(args.seed, args.arm, job["start"], job["stop"])
        if not args.runner:
            return
        ticket = root / f"panel-reservation-{len(records):03d}.json"
        if ticket.exists():
            raise ValueError("Existing reservation requires reconciliation")
        atomic_json(ledger, records)
        atomic_json(ticket, job)
    runner = args.runner.resolve(strict=True)
    command = [sys.executable, str(runner)] if runner.suffix == ".py" else [str(runner)]
    subprocess.run([*command, str(ticket)], check=True)


if __name__ == "__main__":
    main()
