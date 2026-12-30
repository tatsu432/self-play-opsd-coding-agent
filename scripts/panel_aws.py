#!/usr/bin/env python3
"""Run a single reserved evaluation with the private, qualified AWS transport."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from dispatch_panel import (
    ARMS,
    L40S_HOST_TYPES,
    ROOT,
    bootstrap_failure,
    expected_identity,
    validate_limits,
)

from selfplay_opsd.core import read_json
from selfplay_opsd.storage import atomic_json, file_hash

SPOT_OPTIONS = """ --instance-market-options '{"MarketType":"spot","SpotOptions":{"MaxPrice":"3.00","SpotInstanceType":"one-time","InstanceInterruptionBehavior":"terminate"}}'"""


def aws(*args):
    return subprocess.check_output(["aws", *args], text=True, timeout=60).strip()


def on_demand_panel_rate(region: str = "us-east-1") -> float:
    location = {"us-east-1": "US East (N. Virginia)", "us-east-2": "US East (Ohio)"}[region]
    catalog = json.loads(
        aws(
            "pricing",
            "get-products",
            "--region",
            "us-east-1",
            "--service-code",
            "AmazonEC2",
            "--filters",
            "Type=TERM_MATCH,Field=instanceType,Value=g6e.2xlarge",
            f"Type=TERM_MATCH,Field=location,Value={location}",
            "Type=TERM_MATCH,Field=operatingSystem,Value=Linux",
            "Type=TERM_MATCH,Field=tenancy,Value=Shared",
            "Type=TERM_MATCH,Field=preInstalledSw,Value=NA",
            "Type=TERM_MATCH,Field=capacitystatus,Value=Used",
        )
    )
    rates = {
        float(dimension["pricePerUnit"]["USD"])
        for row in catalog["PriceList"]
        if (product := json.loads(row))["product"]["attributes"]["operation"] == "RunInstances"
        for term in product["terms"]["OnDemand"].values()
        for dimension in term["priceDimensions"].values()
    }
    if len(rates) != 1 or not 0 < (rate := rates.pop()) <= 3:
        raise ValueError("No bounded on-demand quote for the qualified L40S host")
    return rate


def once(text, pattern):
    (only,) = re.findall(pattern, text)
    return only


def minutes(value):
    hours, mins, seconds = map(int, value.split(":"))
    if seconds or mins >= 60:
        raise ValueError("Expected whole minutes")
    return hours * 60 + mins


def configure_instance_type(cell: Path, instance_type: str) -> None:
    if instance_type not in L40S_HOST_TYPES:
        raise ValueError("Unsupported L40S host type")
    default = L40S_HOST_TYPES[0]
    for file, old, new in (
        ("gpu-aws.sh", f"--instance-type {default} ", f"--instance-type {instance_type} "),
        ("arm-fixed-cutoff.sh", f'.Type=="{default}"', f'.Type=="{instance_type}"'),
    ):
        path = cell / file
        original = path.read_text()
        if original.count(old) != 1:
            raise ValueError(f"Unexpected private transport in {file}")
        path.write_text(original.replace(old, new))


def configure_smaller_host_zone(cell: Path, zone: str) -> None:
    """Place both staging and compute in a verified subnet of the selected zone."""
    root = cell.parent
    reference = read_json(root / "spot-g6e.4xlarge-subnet-061877a867d0e0b6e.json")["Instances"][0]
    vpc = reference["VpcId"]
    result = json.loads(
        aws(
            "ec2",
            "describe-subnets",
            "--filters",
            f"Name=vpc-id,Values={vpc}",
            f"Name=availability-zone,Values={zone}",
            "Name=state,Values=available",
            "--query",
            "Subnets[*].{SubnetId:SubnetId,VpcId:VpcId,Zone:AvailabilityZone}",
        )
    )
    (subnet,) = result
    if subnet["VpcId"] != vpc or subnet["Zone"] != zone:
        raise ValueError("Unexpected alternate subnet")
    path = cell / "target-subnet.json"
    if path.is_file() and read_json(path) != subnet:
        raise ValueError("Prepared subnet differs from the reserved host zone")
    atomic_json(path, subnet)
    for filename in ("stage-aws.sh", "gpu-aws.sh"):
        script = cell / filename
        text = script.read_text()
        for var, key in (("subnet", "SubnetId"), ("vpc", "VpcId")):
            original = f"""{var}=$(jq -er '.Instances[0].{key}' "$old")"""
            configured = f'{var}=$(jq -er .{key} "$p/target-subnet.json")'
            if text.count(original) == 1 and configured not in text:
                text = text.replace(original, configured)
            elif original in text or text.count(configured) != 1:
                raise ValueError("Unexpected private subnet recipe")
        if filename == "gpu-aws.sh":
            before = '.AvailabilityZone=="us-east-1b"'
            after = f'.AvailabilityZone=="{zone}"'
            if text.count(before) == 1:
                text = text.replace(before, after)
            elif before in text or text.count(after) != 1:
                raise ValueError("Unexpected private volume check")
        script.write_text(text)
        subprocess.run(["bash", "-n", str(script)], check=True)


def validate_scripts(cell: Path, job: dict) -> None:
    payload = cell / "transfer-payload"
    script = (payload / "run.sh").read_text()
    boot = (cell / "gpu-template-boot.sh").read_text()
    cutoff = (cell / "arm-fixed-cutoff.sh").read_text()
    settle = (cell / "gpu-template-settle.sh").read_text()
    launch = (cell / "gpu-aws.sh").read_text()
    execution = job["expected"]
    instance_type = job.get("instance_type", L40S_HOST_TYPES[0])
    market = job.get("market", "spot")
    if market == "on-demand":
        valid_market = (
            instance_type == L40S_HOST_TYPES[1]
            and 0 < job.get("quoted_hourly_usd", 0) <= 3
            and "--instance-market-options" not in launch
            and launch.count(".Market==null") == 1
        )
    else:
        valid_market = market == "spot" and SPOT_OPTIONS in launch
    workload = int(once(script, r"timeout -k 20s (\d+)m apptainer"))
    worker = minutes(once(script, r"--time=([\d:]+)"))
    partition = minutes(once(boot, r"MaxTime=([\d:]+)"))
    supervisor = int(once(boot, r" ubuntu 1 (\d+) "))
    deadline = int(once(cutoff, r"timedelta\(minutes=(\d+)\)"))
    validate_limits(workload, worker, partition, supervisor, deadline)
    if (
        instance_type not in L40S_HOST_TYPES
        or once(launch, r"--instance-type (g6e\.[\w]+) ") != instance_type
        or once(cutoff, r'\.Type=="(g6e\.[\w]+)"') != instance_type
        or f"+ {deadline} * 60" not in settle
        or not valid_market
        or "permit-own-termination.sh" not in launch
        or "arm-fixed-cutoff.sh" not in launch
        or "all(.Disks[]; .Ebs.DeleteOnTermination)" not in launch
        or "SELFPLAY_TERMINATE_INSTANCE_ID" not in boot
        or "panel_progress.py" not in script
        or file_hash(payload / "aws_run_and_terminate.sh")
        != file_hash(ROOT / "scripts/aws_run_and_terminate.sh")
    ):
        raise ValueError("Incomplete cloud safeguards")
    for name, key in (
        ("panel.json", "panel_sha256"),
        ("panel-qualification.json", "qualification_sha256"),
        ("study-protocol.json", "online_protocol_sha256"),
    ):
        if file_hash(payload / name) != execution[key]:
            raise ValueError("Frozen inputs differ")
    if (
        (payload / "source-commit").read_text().strip()
        != "39fd3cf900bfb5c2f46a6b9343ab55d885bda415"
        or (cell / "source-commit").read_bytes() != (payload / "source-commit").read_bytes()
        or once(script, r"--online-checkpoint-sha256 (\w+)") != execution["checkpoint_sha256"]
        or once(script, r"--start (\d+) --count (\d+) --inference-seed (\d+)")
        != (str(job["start"]), str(job["stop"] - job["start"]), "36001")
    ):
        raise ValueError("Evaluator, range or checkpoint changed")
    if job.get("prefetch_model", False):
        stage = (cell / "stage-volume.sh").read_text()
        helper = "stage_qwen35_cache.py"
        if (
            file_hash(payload / helper) != file_hash(ROOT / "scripts" / helper)
            or f"timeout -k 15s 7m python3 {helper}" not in stage
            or "APPTAINERENV_HF_HUB_OFFLINE=1" not in script
        ):
            raise ValueError("Model prefetch differs from the staging reservation")
    subprocess.run(["shasum", "-a", "256", "-c", "transfer.sha256"], cwd=cell, check=True)


def fetch_telemetry(run_dir: Path):
    """Retrieve the last incremental snapshot and its S3 checksum for accounting."""
    from dispatch_panel import proof

    identity = read_json(run_dir / "identity.json")
    report = proof(run_dir / "results", "diagnostics")
    stem = f"{len(report['rows']):03d}"
    folder = run_dir / "progress"
    folder.mkdir(exist_ok=True)
    temp = folder / f"{stem}.tmp"
    metadata = aws(
        "s3api",
        "get-object",
        "--bucket",
        identity["bucket"],
        "--key",
        f"{identity['prefix']}/progress/{stem}.json",
        "--checksum-mode",
        "ENABLED",
        str(temp),
    )
    (folder / f"{stem}-proof.json").write_text(metadata)
    temp.replace(folder / f"{stem}.json")
    progress = proof(folder, stem)
    if progress["diagnostics"] != report or progress["frozen"] != proof(
        run_dir / "results", "frozen"
    ):
        raise ValueError("Progress diverged from terminal evidence")


def prepare_provider_selected_launch(
    cell: Path, stage: Path, *, region: str = "us-east-1", market: str = "on-demand"
) -> Path:
    """Make a portable copy of the verified CPU stage before allocating a GPU."""
    helper = cell.parent / "t29/prepare-flex-workshop-launch.py"
    source = (stage / "volume").read_text().strip()
    volume = json.loads(
        aws("ec2", "describe-volumes", "--volume-ids", source, "--query", "Volumes[0]")
    )
    if (
        volume["VolumeId"] != source
        or not volume["Encrypted"]
        or volume["State"] != "available"
        or volume["Size"] != 35
        or volume["Attachments"]
        or {"Key": "Name", "Value": stage.name} not in volume["Tags"]
    ):
        raise ValueError("Expected the detached verified staging volume")
    flag = "--panel-spot" if market == "spot" else "--panel"
    subprocess.run([sys.executable, str(helper), flag, str(cell)], check=True)
    launch = cell / "gpu-aws-flex.sh"
    subprocess.run(["bash", "-n", str(launch)], check=True)
    snapshot = aws(
        "ec2",
        "create-snapshot",
        "--volume-id",
        source,
        "--description",
        f"Frozen panel input for {cell.name}",
        "--tag-specifications",
        f"ResourceType=snapshot,Tags=[{{Key=Project,Value=repair-selfplay}},{{Key=Name,Value={cell.name}-flex-placement}}]",
        "--query",
        "SnapshotId",
        "--output",
        "text",
    )
    (cell / "placement-snapshot").write_text(snapshot + "\n")
    subprocess.run(
        ["aws", "ec2", "wait", "snapshot-completed", "--snapshot-ids", snapshot],
        check=True,
        timeout=1800,
    )
    receipt = json.loads(
        aws("ec2", "describe-snapshots", "--snapshot-ids", snapshot, "--query", "Snapshots[0]")
    )
    if (
        receipt["SnapshotId"],
        receipt["VolumeId"],
        receipt["State"],
        receipt["Encrypted"],
        receipt["VolumeSize"],
    ) != (snapshot, source, "completed", True, 35):
        raise ValueError("Unexpected portable staging snapshot")
    atomic_json(cell / "placement-snapshot-verified.json", receipt)
    if region == "us-east-2":
        destination = aws(
            "ec2",
            "copy-snapshot",
            "--region",
            region,
            "--source-region",
            "us-east-1",
            "--source-snapshot-id",
            snapshot,
            "--encrypted",
            "--description",
            f"Frozen panel input for {cell.name}",
            "--tag-specifications",
            f"ResourceType=snapshot,Tags=[{{Key=Project,Value=repair-selfplay}},{{Key=Name,Value={cell.name}-ohio-placement}}]",
            "--query",
            "SnapshotId",
            "--output",
            "text",
        )
        (cell / "ohio-snapshot").write_text(destination + "\n")
        subprocess.run(
            [
                "aws",
                "ec2",
                "wait",
                "snapshot-completed",
                "--region",
                region,
                "--snapshot-ids",
                destination,
            ],
            check=True,
            timeout=2400,
        )
        copy = json.loads(
            aws(
                "ec2",
                "describe-snapshots",
                "--region",
                region,
                "--snapshot-ids",
                destination,
                "--query",
                "Snapshots[0]",
            )
        )
        if (copy["SnapshotId"], copy["State"], copy["Encrypted"], copy["VolumeSize"]) != (
            destination,
            "completed",
            True,
            35,
        ) or {"Key": "Name", "Value": f"{cell.name}-ohio-placement"} not in copy["Tags"]:
            raise ValueError("Unexpected regional staging snapshot")
        atomic_json(cell / "ohio-snapshot-verified.json", copy)
        subprocess.run(
            [
                sys.executable,
                str(helper.with_name("recover-panel-ohio.py")),
                "--render-only",
                str(cell),
            ],
            check=True,
        )
        launch = cell / "gpu-aws-flex-ohio.sh"
    return launch


def configure_staging_receipt_acknowledgment(cell: Path) -> None:
    """Keep the CPU instance available until its staged receipt is read."""
    boot = cell / "stage-template-boot.sh"
    transfer = cell / "stage-template-transfer.sh"
    boot_text = boot.read_text()
    transfer_text = transfer.read_text()
    final_sleep = "sleep 15\n"
    read_receipt = "'cat /mnt/selfplay/staged.ok'"
    if boot_text.count(final_sleep) != 1 or transfer_text.count(read_receipt) != 1:
        raise ValueError("Unknown staging receipt transport")
    boot.write_text(
        boot_text.replace(
            final_sleep,
            """for attempt in $(seq 1 35); do
    if test -f /mnt/selfplay/.staging-received; then break; fi
    sleep 2
done
""",
        )
    )
    transfer.write_text(
        transfer_text.replace(
            read_receipt,
            "'test -s /mnt/selfplay/staged.ok && cat /mnt/selfplay/staged.ok && touch /mnt/selfplay/.staging-received'",
        )
    )
    for script in (boot, transfer):
        subprocess.run(["bash", "-n", str(script)], check=True)


def prepare_initial(cell: Path, job: dict) -> None:
    """Render the first slice only for a verified endpoint pair."""
    seed = job["expected"]["training_seed"]
    arm = job["expected"]["method"]
    if seed == 2026:
        raise ValueError("Restore the independently prepared seed-2026 recipe")
    if (job["start"], job["stop"]) != (0, 20):
        raise ValueError("The first timing reservation must cover 20 attempts")
    for method in ARMS:
        expected_identity(cell.parent, seed, method)
    subprocess.run(
        [
            sys.executable,
            str(cell.parent / "prepare-online-panel-slice.py"),
            str(seed),
            arm,
            "0",
            "--prepare-first-pair",
        ],
        check=True,
    )
    shutil.copyfile(cell / "stage-volume.sh", cell / "stage-volume-original.sh")
    prepare_transport(cell, job)


def prepare_followup(cell: Path, job: dict) -> None:
    """Reuse verified first-slice inputs and render fresh, independent transport."""
    initial = cell.with_name(cell.name[:-3] + "000")
    if job["start"] == 0 or not (initial / "gpu-prepared").exists():
        raise ValueError("An independently prepared first package is required")
    cell.mkdir(mode=0o700)
    for name in ("audited.json.gz", "data.tgz"):
        (cell / name).symlink_to((initial / name).resolve(strict=True))
    for name in ("manifest.json", "source-commit", "presign.py", "resume-receipt.json"):
        shutil.copyfile(initial / name, cell / name)
    clean_stage = initial / "stage-volume-original.sh"
    if not clean_stage.is_file():
        clean_stage = initial / "stage-volume.sh"
    shutil.copyfile(clean_stage, cell / "stage-volume.sh")
    shutil.copytree(initial / "transfer-payload", cell / "transfer-payload")
    prepare_transport(cell, job)


def prepare_transport(cell: Path, job: dict) -> None:
    # Always render from the qualified unmodified host recipe, even if a later
    # seed's initial slice used a smaller host or a prefetched model.
    template = cell.parent / f"panel-b2026-{job['expected']['method']}-i000"
    for name in ("stage-aws.sh", "gpu-aws.sh", "arm-fixed-cutoff.sh"):
        shutil.copyfile(template / name, cell / name)
    for pattern in ("stage-template-*", "gpu-template-*"):
        for source in template.glob(pattern):
            shutil.copyfile(source, cell / source.name)
    configure_staging_receipt_acknowledgment(cell)
    stage = cell / "stage-aws.sh"
    stage.write_text(stage.read_text().replace(template.name, cell.name))
    payload = cell / "transfer-payload"
    shutil.copyfile(
        template / "transfer-payload" / "panel_progress.py", payload / "panel_progress.py"
    )
    run = payload / "run.sh"
    original = (template / "transfer-payload" / "run.sh").read_text()
    marker = job["expected"]["checkpoint_sha256"]
    if original.count("--start 0 --count 20 ") != 1 or not re.fullmatch(r"[a-f0-9]{64}", marker):
        raise ValueError("First recipe or checkpoint marker changed")
    script, count = re.subn(r"(?<=--online-checkpoint-sha256 )[a-f0-9]{64}", marker, original)
    if count != 1:
        raise ValueError("Expected one checkpoint anchor in the evaluator recipe")
    run.write_text(
        script.replace(
            "--start 0 --count 20 ", f"--start {job['start']} --count {job['stop'] - job['start']} "
        )
    )
    if job.get("prefetch_model", False):
        source = ROOT / "scripts/stage_qwen35_cache.py"
        shutil.copyfile(source, payload / source.name)
        shutil.copyfile(ROOT / "scripts/panel_progress.py", payload / "panel_progress.py")
        stage_volume = cell / "stage-volume.sh"
        content = stage_volume.read_text()
        anchor = "# Public code and reproducible transport wrappers can be regenerated."
        if content.count(anchor) != 1:
            raise ValueError("Unexpected model cache staging hook")
        prefetch = """if timeout -k 15s 7m python3 stage_qwen35_cache.py --hf-home "$PWD/hf" > model-cache-receipt.tmp; then
    mv model-cache-receipt.tmp model-cache-receipt.json
    echo "Verified model cache staged on CPU"
else
    rm -f model-cache-receipt.tmp
    snapshots=hf/hub/models--Qwen--Qwen3.5-4B/snapshots
    if test -d "$snapshots"; then
        find "$snapshots" -mindepth 1 -maxdepth 1 -type d -name '.staging-*' -exec rm -r -- {} +
    fi
    echo "CPU model cache incomplete. GPU worker will use its normal pinned download."
fi

"""
        stage_volume.write_text(content.replace(anchor, prefetch + anchor))
        run.write_text(
            run.read_text().replace(
                "mkdir -p hf work output",
                """mkdir -p hf work output
if [[ -s model-cache-receipt.json ]]; then
    export APPTAINERENV_HF_HUB_OFFLINE=1
fi""",
            )
        )
    configure_instance_type(cell, job.get("instance_type", L40S_HOST_TYPES[0]))
    if job.get("market") == "on-demand":
        launch = cell / "gpu-aws.sh"
        text = launch.read_text()
        if text.count(SPOT_OPTIONS) != 1 or text.count('.Market=="spot"') != 1:
            raise ValueError("Unexpected market in qualified L40S template")
        launch.write_text(
            text.replace(SPOT_OPTIONS, "").replace('.Market=="spot"', ".Market==null")
        )
    for path in (
        run,
        stage,
        cell / "stage-volume.sh",
        cell / "gpu-aws.sh",
        cell / "arm-fixed-cutoff.sh",
    ):
        subprocess.run(["bash", "-n", str(path)], check=True)
    with tarfile.open(cell / "control.tgz", "w:gz") as archive:
        archive.add(payload, arcname=".")
    (cell / "transfer.sha256").write_text(
        "".join(
            f"{file_hash(cell / name)}  {name}\n"
            for name in ("control.tgz", "audited.json.gz", "data.tgz")
        )
    )
    (cell / "t29-reserved").touch(exist_ok=False)


def run(ticket: Path):
    job = read_json(ticket)
    root = ticket.parent
    expected = job["expected"]
    region = job.get("region", "us-east-1")
    arm = expected["method"]
    seed = expected["training_seed"]
    jobs = read_json(root / "panel-dispatch.json")
    if (
        not re.fullmatch(r"panel-reservation-\d{3}.json", ticket.name)
        or jobs[int(ticket.stem.split("-")[-1]) - 1] != job
        or "result" in job
        or not 0 <= job["start"] < job["stop"] <= 200
        or expected_identity(root, seed, arm) != expected
    ):
        raise ValueError("Invalid or settled reservation")
    name = f"panel-b{seed}-{arm}-i{job['start']:03d}"
    cell = root / name
    if (root / "stop-panel").exists():
        raise ValueError("Panel dispatch stopped")
    if not (root / "aws-compute-paused").is_file():
        raise ValueError("Expected the launch pause to remain in force")
    if not cell.exists():
        if job["start"] == 0:
            prepare_initial(cell, job)
        else:
            prepare_followup(cell, job)
    if not (cell / "t29-reserved").is_file():
        raise ValueError("Need the global pause and the scoped prepared package")
    if (cell / "stage-pending").exists() or (cell / "gpu-prepared").exists():
        raise ValueError("Reconcile existing dispatch")
    account = aws("sts", "get-caller-identity", "--query", "Account", "--output", "text")
    if account != (root / "archive-auth-account").read_text().strip():
        raise ValueError("Unexpected account")
    if (
        job.get("market") == "on-demand"
        and on_demand_panel_rate(region) != job["quoted_hourly_usd"]
    ):
        raise ValueError("The on-demand quote changed before launch")
    if job.get("instance_type") == L40S_HOST_TYPES[1]:
        configure_smaller_host_zone(
            cell, job.get("availability_zone", "us-east-1d" if arm == "B" else "us-east-1a")
        )
    boot = cell / "gpu-template-boot.sh"
    boot_text = boot.read_text()
    old_lock_wait = "DPkg::Lock::Timeout=90 "
    new_lock_wait = "DPkg::Lock::Timeout=300 "
    if boot_text.count(old_lock_wait) == 2 and new_lock_wait not in boot_text:
        boot.write_text(boot_text.replace(old_lock_wait, new_lock_wait))
    elif old_lock_wait in boot_text or boot_text.count(new_lock_wait) != 2:
        raise ValueError("Unexpected GPU package installation template")
    validate_scripts(cell, job)
    archive = read_json(cell / "resume-receipt.json")
    endpoint_path = Path((root / f"online-b{seed}-{arm}-endpoint").read_text().strip())
    if archive != read_json(endpoint_path)["durable_checkpoint"]:
        raise ValueError("Staged archive does not match the completed endpoint")
    prefix = f"selfplay-{name.lower()}-"
    remote = json.loads(
        aws(
            "s3api",
            "list-object-versions",
            "--bucket",
            archive["bucket"],
            "--prefix",
            f"research/diagnostics/{prefix}",
        )
    )
    active = aws(
        "ec2",
        "describe-instances",
        "--filters",
        f"Name=tag:Name,Values={prefix}*",
        "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped",
        "--query",
        "length(Reservations[].Instances[])",
        "--output",
        "text",
    )
    if region == "us-east-2":
        ohio_active = aws(
            "ec2",
            "describe-instances",
            "--region",
            region,
            "--filters",
            f"Name=tag:Name,Values={prefix}*",
            "Name=instance-state-name,Values=pending,running,shutting-down,stopping,stopped",
            "--query",
            "length(Reservations[].Instances[])",
            "--output",
            "text",
        )
        if ohio_active != "0":
            raise ValueError("Prior slice in the secondary AWS region")
    expected_failures = set()
    for prior in jobs:
        if (
            prior["expected"] == expected
            and prior["start"] == job["start"]
            and bootstrap_failure(root, prior)
        ):
            zero = read_json(Path(prior["result"]["path"]).parent / "bootstrap-zero-attempts.json")
            if zero["bucket"] != archive["bucket"]:
                raise ValueError("Bootstrap receipt belongs to a different bucket")
            expected_failures.add((zero["key"], zero["version"]))
    if (
        remote.get("IsTruncated")
        or {(row["Key"], row["VersionId"]) for row in remote.get("Versions", [])}
        != expected_failures
        or remote.get("DeleteMarkers")
        or active != "0"
    ):
        raise ValueError("Prior slice on AWS")
    (cell / "dispatch-claim").mkdir()
    pause_hash = file_hash(root / "aws-compute-paused")
    for phase in ("stage", "gpu"):
        script = cell / f"{phase}-aws.sh"
        if phase == "gpu":
            if (
                file_hash(root / "aws-compute-paused") != pause_hash
                or (root / "stop-panel").exists()
            ):
                raise ValueError("Dispatch stopped after staging. Reconcile the detached volume.")
            stage = cell / (cell / "stage-pending").read_text().strip()
            if (
                not (stage / "terminated-and-cleaned").exists()
                or not (stage / "staged-receipt").stat().st_size
            ):
                raise ValueError("CPU staging is not reconciled")
            if job.get("placement") == "provider-selected":
                script = prepare_provider_selected_launch(
                    cell, stage, region=region, market=job.get("market", "spot")
                )
                if (
                    file_hash(root / "aws-compute-paused") != pause_hash
                    or (root / "stop-panel").exists()
                ):
                    raise ValueError("Dispatch stopped after copying the verified stage")
        with (cell / f"{phase}-live.log").open("x") as log:
            result = subprocess.run(["bash", str(script)], stdout=log, stderr=subprocess.STDOUT)
        if phase == "stage":
            result.check_returncode()
    run_dir = cell / (cell / "gpu-prepared").read_text().strip()
    if (run_dir / "cleaned-at").is_file():
        cleanup = {
            "us-east-1": "clean-replay-cutoff.sh",
            "us-east-2": "clean-replay-cutoff-ohio.sh",
        }[region]
        subprocess.run(["bash", str(root / cleanup), str(run_dir)], check=True)
        observed = read_json(run_dir / "attached-instance.json").get("Type")
        if observed != job.get("instance_type", L40S_HOST_TYPES[0]):
            raise ValueError("The observed host differs from the reserved L40S type")
        if job.get("availability_zone"):
            (instance,) = read_json(run_dir / "launch.json")["Instances"]
            if instance["Placement"]["AvailabilityZone"][:-1] != region:
                raise ValueError("The observed region differs from the reservation")
            if (
                job.get("placement") != "provider-selected"
                and instance["Placement"]["AvailabilityZone"] != job["availability_zone"]
            ):
                raise ValueError("The observed zone differs from the reservation")
            if instance.get("InstanceLifecycle", "on-demand") != job.get("market", "spot"):
                raise ValueError("The observed market differs from the reservation")
        fetch_telemetry(run_dir)
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/dispatch_panel.py"),
                str(root),
                str(seed),
                arm,
                "--settle",
                str(run_dir / "results"),
            ],
            check=True,
        )
    result.check_returncode()


if __name__ == "__main__":
    os.umask(0o077)
    os.environ.update(AWS_PROFILE="selfplay-research", AWS_REGION="us-east-1", AWS_PAGER="")
    run(Path(sys.argv[1]).resolve(strict=True))
