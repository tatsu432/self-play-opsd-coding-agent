#!/usr/bin/env python3
"""Standard-library allocation entrypoint; no host training environment required."""

from __future__ import annotations

import base64
import csv
import hashlib
import json
import os
import platform
import pwd
import re
import secrets
import selectors
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def sampled_device_usage(path: Path, devices: list, interval: float = 1.0):
    """Sample complete allocated devices and GPU-process RSS; peaks are lower bounds."""
    stop = threading.Event()
    uuids = {d["uuid"].removeprefix("GPU-").lower() for d in devices}

    def query(fields, kind):
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-" + kind + "=" + fields,
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return list(csv.reader(result.stdout.splitlines(), skipinitialspace=True))

    def sample():
        path.parent.mkdir(parents=True, exist_ok=True)
        while True:
            row = {
                "timestamp": time.time(),
                "interval_seconds": interval,
                "peak_interpretation": "sampled lower bound",
            }
            try:
                row["devices"] = [
                    {"uuid": uuid, "used_mib": int(used), "total_mib": int(total)}
                    for uuid, used, total in query("uuid,memory.used,memory.total", "gpu")
                    if uuid.removeprefix("GPU-").lower() in uuids
                ]
                processes = []
                for uuid, pid, memory in query("gpu_uuid,pid,used_gpu_memory", "compute-apps"):
                    if uuid.removeprefix("GPU-").lower() not in uuids:
                        continue
                    item = {
                        "uuid": uuid,
                        "pid": int(pid),
                        "gpu_memory_mib": memory,
                        "process_name": None,
                    }
                    try:
                        item["process_name"] = (
                            (Path("/proc") / pid / "comm").read_text().strip()[:80]
                        )
                        status = Path("/proc") / pid / "status"
                        item["host_rss_kib"] = next(
                            int(line.split()[1])
                            for line in status.read_text().splitlines()
                            if line.startswith("VmRSS:")
                        )
                    except (OSError, StopIteration):
                        item["host_rss_kib"] = None
                    processes.append(item)
                row["processes"] = processes
            except (OSError, ValueError, subprocess.SubprocessError) as exc:
                row["sampling_error"] = str(exc)[:500]
            with path.open("a") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            if stop.wait(interval):
                break

    thread = threading.Thread(target=sample, daemon=True)
    if devices:
        thread.start()
    try:
        yield
    finally:
        stop.set()
        if devices:
            thread.join(timeout=12)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def write(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    with tmp.open("w") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, path)


def checked_image(path: str, expected: str):
    if sha256(Path(path)) != expected:
        raise ValueError("Pinned image SHA-256 mismatch")


@contextmanager
def allocation_telemetry(env: dict):
    """Sample actual Slurm allocation cost, including startup and prior attempts."""
    if env["SELFPLAY_OPERATION"] != "train":
        yield
        return
    stop = threading.Event()
    root = (
        Path(env["SELFPLAY_RUNS"])
        / env["SELFPLAY_STUDY"]
        / f"{env['SELFPLAY_METHOD']}-seed{env['SELFPLAY_SEED']}"
    )
    samples = root / "state/allocation-samples.jsonl"
    ledger_path = Path(env["SELFPLAY_RUNS"]).parent / "state" / f"{env['SELFPLAY_RUN_ID']}.json"

    def sample():
        while not stop.is_set():
            try:
                ledger = json.loads(ledger_path.read_text())
                jobs = {str(a["job_id"]) for a in ledger.get("attempts", [])}
                jobs.add(str(env["SLURM_JOB_ID"]))
                if not all(j.isdigit() for j in jobs):
                    raise ValueError("Invalid job identity")
                result = subprocess.run(
                    [
                        "sacct",
                        "-n",
                        "-P",
                        "-X",
                        "-j",
                        ",".join(sorted(jobs)),
                        "--format=JobIDRaw,ElapsedRaw,AllocTRES",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                    check=True,
                )
                hours = 0.0
                observed = set()
                for line in result.stdout.splitlines():
                    job, seconds, tres, *_ = line.split("|")
                    if job not in jobs:
                        continue
                    resources = dict(part.split("=", 1) for part in tres.split(",") if "=" in part)
                    count = resources.get("gres/gpu")
                    if count is None:
                        count = str(
                            sum(int(v) for k, v in resources.items() if k.startswith("gres/gpu:"))
                        )
                    hours += int(seconds) * int(count) / 3600
                    observed.add(job)
                if observed != jobs:
                    raise ValueError("Accounting incomplete")
                samples.parent.mkdir(parents=True, exist_ok=True)
                with samples.open("a") as stream:
                    stream.write(
                        json.dumps(
                            {
                                "timestamp": time.time(),
                                "allocated_gpu_hours": hours,
                                "job_id": env["SLURM_JOB_ID"],
                            }
                        )
                        + "\n"
                    )
            except Exception:
                # Missing/lagged accounting is explicit; never substitute an invented cost.
                pass
            stop.wait(60)

    thread = threading.Thread(target=sample, name="slurm-telemetry", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stop.set()
        thread.join(timeout=1)


def diagnostic_command(args: list[str], env: dict) -> dict:
    """Bounded, allowlisted commands only; never dump the process environment."""
    try:
        result = subprocess.run(args, capture_output=True, text=True, env=env, timeout=30)
        return {
            "exit_code": result.returncode,
            "stdout": result.stdout[:512000],
            "stderr": result.stderr[:2000],
        }
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"exit_code": -1, "error": str(error)}


def device_access(minor: str) -> bool:
    """Test the kernel's device policy without creating a CUDA context."""
    path = Path("/dev") / ("nvidia" + minor)
    metadata = path.stat()
    if not stat.S_ISCHR(metadata.st_mode) or os.minor(metadata.st_rdev) != int(minor):
        raise ValueError("NVIDIA device node/minor mismatch")
    try:
        descriptor = os.open(path, os.O_RDWR | os.O_CLOEXEC)
    except PermissionError:
        return False
    os.close(descriptor)
    return True


def allocated_gpus(env: dict, report: Path | None = None) -> list[dict]:
    """Prove physical ownership using Slurm's enforced device access, not ordinals."""
    result = {
        "schema_version": 3,
        "job_id": env.get("SLURM_JOB_ID"),
        "host": platform.node(),
        "ready": False,
        "slurm_job_gpus": env.get("SLURM_JOB_GPUS"),
        "slurm_cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
        "image_sha256": env.get("SELFPLAY_TRAINER_SHA256"),
    }
    if report:
        write(report, result)
    try:
        return resolve_gpus(env, result, report)
    except Exception as error:
        result["error"] = str(error)
        result["failure_category"] = "allocation"
        raise
    finally:
        if report:
            write(report, result)


def resolve_gpus(env: dict, result: dict, report: Path | None) -> list[dict]:
    count = int(env["SELFPLAY_GPU_COUNT"])
    identifiers = env.get("SLURM_JOB_GPUS", "").split(",")
    mask = env.get("CUDA_VISIBLE_DEVICES", "").split(",")
    if (
        len(identifiers) != count
        or len(set(identifiers)) != count
        or not all(identifiers)
        or len(mask) != count
        or len(set(mask)) != count
        or not all(mask)
    ):
        raise ValueError("Missing or inconsistent Slurm GPU allocation/mask")
    commands = {
        "inventory": [
            "nvidia-smi",
            "--query-gpu=index,uuid,pci.bus_id",
            "--format=csv,noheader,nounits",
        ],
        "xml_inventory": ["nvidia-smi", "-q", "-x"],
        "slurm_job": ["scontrol", "show", "job", "-o", env["SLURM_JOB_ID"]],
    }
    for name, command in commands.items():
        result[name] = diagnostic_command(command, env)
        if report:
            write(report, result)
        if result[name]["exit_code"]:
            raise ValueError("Allocation diagnostic failed: " + name)
    inventory = result["inventory"]["stdout"]
    cgroup = Path("/proc/self/cgroup").read_text()
    result["cgroup_membership"] = cgroup
    job = result["slurm_job"]["stdout"]
    job_id = env["SLURM_JOB_ID"]
    if not re.search(r"(?:^|/)job_" + re.escape(job_id) + r"(?:/|$)", cgroup.strip()):
        raise ValueError("Process is not in its Slurm job cgroup")
    if (
        not re.search(r"(?:^|\s)JobId=" + re.escape(job_id) + r"(?:\s|$)", job)
        or "JobState=RUNNING" not in job
        or "NumNodes=1 " not in job
        or not re.search(r"(?:^|,)gres/gpu=" + str(count) + r"(?:,|\s|$)", job)
    ):
        raise ValueError("Live Slurm allocation does not match requested GPU count")
    # Minor Number is available in the full XML query, not --query-gpu on
    # the Yale driver. Join by UUID instead of relying on XML element order.
    xml_inventory = ET.fromstring(result["xml_inventory"]["stdout"])
    result["gpu_processes"] = []
    for gpu in xml_inventory.findall("gpu"):
        for process in gpu.findall("processes/process_info"):
            pid = process.findtext("pid", "").strip()
            if not pid.isdigit():
                continue
            info = {
                "pid": int(pid),
                "uuid": gpu.findtext("uuid"),
                "name": process.findtext("process_name"),
                "used_memory": process.findtext("used_memory"),
            }
            try:
                info["cgroup_membership"] = (Path("/proc") / pid / "cgroup").read_text()
                info["status"] = [
                    line
                    for line in (Path("/proc") / pid / "status").read_text().splitlines()
                    if line.startswith(("Name:", "Uid:", "PPid:"))
                ]
            except OSError as error:
                info["inspection_error"] = str(error)
            result["gpu_processes"].append(info)
    minors = {}
    for gpu in xml_inventory.findall("gpu"):
        uuid = gpu.findtext("uuid", "").strip()
        if uuid in minors:
            raise ValueError("Duplicate NVIDIA GPU UUID in XML inventory")
        minors[uuid] = gpu.findtext("minor_number", "").strip()
    devices = []
    for fields in csv.reader(inventory.splitlines(), skipinitialspace=True):
        if len(fields) != 3:
            raise ValueError("Invalid NVIDIA GPU inventory")
        index, uuid, bus = [field.strip() for field in fields]
        minor = minors.get(uuid, "")
        if not minor.isdigit():
            raise ValueError("Missing NVIDIA device minor")
        if not re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", uuid):
            raise ValueError("Invalid NVIDIA GPU UUID")
        devices.append({"index": index, "minor": minor, "uuid": uuid, "pci_bus_id": bus})
    if len({d["uuid"] for d in devices}) != len(devices) or len(
        {d["minor"] for d in devices}
    ) != len(devices):
        raise ValueError("Duplicate NVIDIA inventory identity")
    for device in devices:
        device["accessible"] = device_access(device["minor"])
    result["devices"] = devices
    selected = sorted([d for d in devices if d["accessible"]], key=lambda d: d["pci_bus_id"])
    if len(selected) != count:
        raise ValueError(
            "Slurm device policy permits an unexpected GPU count; inspect site configuration"
        )
    uuid_ids = [identifier for identifier in identifiers if identifier.startswith("GPU-")]
    if uuid_ids and set(uuid_ids) != {d["uuid"] for d in selected}:
        raise ValueError("Slurm GPU UUIDs disagree with enforced device access")
    result["allocated"] = selected
    result["ownership_verified"] = True
    return selected


def verify_container_gpus(command: list[str], env: dict, devices: list[dict], report: Path):
    """Check actual CUDA UUIDs and initial occupancy before any model is loaded."""
    result = (json.loads(report.read_text()) if report.is_file() else {}) | {
        "job_id": env["SLURM_JOB_ID"],
        "image_sha256": env["SELFPLAY_TRAINER_SHA256"],
        "slurm_job_gpus": env["SLURM_JOB_GPUS"],
        "slurm_cuda_visible_devices": env["CUDA_VISIBLE_DEVICES"],
        "allocated": devices,
        "ready": False,
    }
    try:
        # vLLM 0.11 parses this mask as integer NVML indices. Never assume
        # those indices equal CUDA ordinals: prove the resulting CUDA UUIDs
        # below, before model loading, and retain this exact mask for training.
        mask = ",".join(device["index"] for device in devices)
        if not devices or any(not device["index"].isdigit() for device in devices):
            raise ValueError("Allocated GPU indices are missing or invalid")
        env["APPTAINERENV_CUDA_VISIBLE_DEVICES"] = mask
        result["container_cuda_visible_devices"] = mask
        probe = (
            "import json, torch; "
            "print(json.dumps([dict(uuid=str(torch.cuda.get_device_properties(i).uuid), "
            "name=torch.cuda.get_device_name(i), free_bytes=torch.cuda.mem_get_info(i)[0], "
            "total_bytes=torch.cuda.mem_get_info(i)[1]) "
            "for i in range(torch.cuda.device_count())]))"
        )
        visible = json.loads(
            subprocess.check_output(
                command + ["python", "-c", probe], env=env, text=True, timeout=120
            )
        )
        result["visible"] = visible
        expected = [d["uuid"].removeprefix("GPU-").lower() for d in devices]
        actual = [d["uuid"].removeprefix("GPU-").lower() for d in visible]
        if actual != expected:
            raise ValueError("Container CUDA UUIDs do not match the Slurm allocation")
        # Driver/context overhead is small. A substantially occupied GPU cannot
        # establish model memory fit and must not trigger larger-GPU fallback.
        if any(d["total_bytes"] - d["free_bytes"] > 2 * 1024**3 for d in visible):
            raise ValueError("Allocated GPU is already occupied; inspect allocation before retry")
        result["ready"] = True
    except Exception as error:
        result["error"] = str(error)
        raise
    finally:
        write(report, result)


@contextmanager
def sampled_scratch_usage(path: Path):
    """Sample this build's logical file sizes, excluding symlinks and other jobs."""
    usage = {"sampled_peak_logical_bytes": 0}
    stopped = threading.Event()

    def sample():
        total = 0
        # os.walk tolerates directories removed by Apptainer between scans;
        # pathlib.rglob on the site's Python 3.9 can raise during iteration.
        for directory, _, filenames in os.walk(path):
            for filename in filenames:
                item = Path(directory) / filename
                try:
                    if not item.is_symlink() and item.is_file():
                        total += item.stat().st_size
                except FileNotFoundError:
                    continue
        usage["sampled_peak_logical_bytes"] = max(usage["sampled_peak_logical_bytes"], total)

    def monitor():
        while not stopped.wait(10):
            sample()

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    try:
        yield usage
    finally:
        stopped.set()
        thread.join()
        sample()


def convert(env: dict):
    archive = Path(env["SELFPLAY_ARCHIVE"])
    target = Path(env["SELFPLAY_IMAGE_TARGET"])
    expected = env["SELFPLAY_ARCHIVE_SHA256"]
    checked_image(str(archive), expected)
    manifest = Path(env["SELFPLAY_IMAGE_MANIFEST"])
    if manifest.exists():
        report = json.loads(manifest.read_text())
        if report.get("archive_sha256") == expected:
            checked_image(report["path"], report["sha256"])
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    # Space for extraction plus SIF compression; never use the home filesystem.
    import shutil

    cache = Path(env["SELFPLAY_CACHE"])
    cache.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(cache).free < archive.stat().st_size * 3:
        raise ValueError("Insufficient scratch space for archive extraction and SIF")
    staged = target.with_suffix(".pending.sif")
    try:
        subprocess.run(
            ["apptainer", "build", "--force", str(staged), f"docker-archive:{archive}"],
            check=True,
            env=env
            | {"APPTAINER_CACHEDIR": str(cache / "apptainer"), "APPTAINER_TMPDIR": str(cache)},
        )
        os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    report = json.loads(base64.b64decode(env["SELFPLAY_IMAGE_METADATA"])) | {
        "path": str(target),
        "sha256": sha256(target),
        "archive_sha256": expected,
        "architecture": platform.machine(),
        "ready": True,
    }
    write(manifest, report)
    write(target.with_suffix(".json"), report)


def source_image(env: dict):
    """Build trusted committed sources, independently of candidate worker capabilities."""
    metadata = json.loads(base64.b64decode(env["SELFPLAY_IMAGE_METADATA"]))
    key = hashlib.sha256(
        json.dumps(metadata, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()
    if key != env["SELFPLAY_BUILD_KEY"] or platform.machine() != "x86_64":
        raise ValueError("Source build identity or architecture mismatch")
    root = Path(env["SELFPLAY_PROJECT"])
    if (
        subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
        != metadata["source_commit"]
    ):
        raise ValueError("Source build checkout mismatch")
    task19 = metadata["kind"] == "task19-trainer"
    directory = "/opt/task19" if task19 else "/opt/selfplay"
    python = directory + "/.venv/bin/python"
    lock_path = "docker/task19/uv.lock" if task19 else "uv.lock"
    checked_image(str(root / lock_path), metadata["lock_sha256"])
    if metadata["kind"] in {"trainer", "task19-trainer"}:
        dockerfile = "task19.Dockerfile" if task19 else "trainer.Dockerfile"
        checked_image(str(root / "docker" / dockerfile), metadata["dockerfile_sha256"])
    definition = Path(env["SELFPLAY_BUILD_DEFINITION"])
    checked_image(str(definition), metadata["definition_sha256"])
    target, manifest = Path(env["SELFPLAY_IMAGE_TARGET"]), Path(env["SELFPLAY_IMAGE_MANIFEST"])
    if manifest.exists():
        existing = json.loads(manifest.read_text())
        if existing.get("build_key") == key:
            checked_image(existing["path"], existing["sha256"])
            return
    check = metadata["kind"] == "build-check"
    cache = Path(env["SELFPLAY_CACHE"]).parent / "image-builds"
    cache.mkdir(parents=True, exist_ok=True)
    minimum = (2 if check else 50 if task19 else 150) * 1024**3
    if shutil.disk_usage(cache).free < minimum:
        raise ValueError(f"Insufficient build scratch capacity: need {minimum // 1024**3} GiB")
    if shutil.disk_usage(target.parent).free < (1 if check else 10 if task19 else 30) * 1024**3:
        raise ValueError("Insufficient project capacity for completed SIF")
    started = time.monotonic()
    staged = target.with_name(f".{env['SLURM_JOB_ID']}.pending.sif")
    version = subprocess.check_output(["apptainer", "version"], text=True).strip()
    initial_free = shutil.disk_usage(cache).free
    python_version = None
    squashfs_memory_gib = 1 if check else 8
    squashfs_processors = 2 if check else 8
    try:
        with tempfile.TemporaryDirectory(prefix=f"{key[:12]}-", dir=cache) as temporary:
            build = Path(temporary)
            context = build / "context"
            context.mkdir()
            for relative, expected in metadata["context_files"].items():
                path = root / relative
                if (
                    Path(relative).is_absolute()
                    or ".." in Path(relative).parts
                    or path.is_symlink()
                    or not path.resolve().is_relative_to(root.resolve())
                ):
                    raise ValueError("Source context path escapes immutable checkout")
                checked_image(str(path), expected)
                destination = context / relative
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
            recipe = build / "image.def"
            shutil.copyfile(definition, recipe)
            process_env = dict(env)
            # Build setup receives no trainer/worker/W&B credentials or implicit
            # host binds. No host privilege changes are made here.
            for name in list(process_env):
                if name.startswith(("APPTAINERENV_", "SINGULARITYENV_")) or name in {
                    "SELFPLAY_WORKER_TOKEN",
                    "WANDB_API_KEY",
                    "WANDB_ENTITY",
                    "APPTAINER_BIND",
                    "APPTAINER_BINDPATH",
                }:
                    process_env.pop(name)
            process_env.update(
                {"APPTAINER_CACHEDIR": str(build / "cache"), "APPTAINER_TMPDIR": str(build / "tmp")}
            )
            (build / "tmp").mkdir()
            with sampled_scratch_usage(build) as usage:
                subprocess.run(
                    [
                        "apptainer",
                        "build",
                        "--force",
                        "--mksquashfs-args",
                        f"-mem {squashfs_memory_gib}G -processors {squashfs_processors}",
                        str(staged),
                        str(recipe),
                    ],
                    cwd=context,
                    env=process_env,
                    check=True,
                    timeout=780 if check else 13800,
                )
            command = [
                "apptainer",
                "exec",
                "--containall",
                "--cleanenv",
                "--no-home",
                "--pwd",
                directory,
                str(staged),
            ]
            if check:
                subprocess.run(
                    [
                        "apptainer",
                        "run",
                        "--containall",
                        "--cleanenv",
                        "--no-home",
                        "--pwd",
                        directory,
                        str(staged),
                    ],
                    env=process_env,
                    check=True,
                    timeout=60,
                )
            else:
                python_version = subprocess.check_output(
                    command
                    + [
                        python,
                        "-c",
                        "import platform; print(platform.python_version())",
                    ],
                    env=process_env,
                    text=True,
                    timeout=30,
                ).strip()
                if python_version.split(".")[:2] != ["3", "12"]:
                    raise ValueError("Trainer requires the pinned base's Python 3.12 interpreter")
                packages = (
                    (("torch", "2.10.0"), ("transformers", "5.13.0"), ("peft", "0.19.1"))
                    if task19
                    else (
                        ("torch", "2.8.0"),
                        ("transformers", "4.57.1"),
                        ("peft", "0.17.1"),
                        ("verl", "0.7.1"),
                        ("vllm", "0.11.0"),
                    )
                )
                validation = (
                    "import importlib.metadata as m, torch, transformers, peft; "
                    + (
                        "from transformers import Qwen3_5ForConditionalGeneration; "
                        if task19
                        else "import verl, vllm; "
                    )
                    + "; ".join(
                        f"assert m.version({package!r}).split('+')[0]=={expected!r}"
                        for package, expected in packages
                    )
                )
                subprocess.run(
                    command + [python, "-c", validation],
                    env=process_env,
                    check=True,
                    timeout=180,
                )
                if subprocess.check_output(
                    command + ["uv", "--version"], env=process_env, text=True, timeout=30
                ).split()[:2] != ["uv", "0.8.15"]:
                    raise ValueError("Trainer uv version mismatch")
                if not task19:
                    subprocess.run(
                        command + ["/opt/selfplay/.venv/bin/selfplay", "--help"],
                        env=process_env,
                        check=True,
                        timeout=180,
                    )
            # Measure retained scratch use before deleting this build's context,
            # extracted image and temporary cache. Filesystem changes by other
            # jobs may affect the free-space delta; it is not a peak guarantee.
            scratch_bytes = sum(
                p.stat().st_size for p in build.rglob("*") if p.is_file() and not p.is_symlink()
            )
            free_delta = max(0, initial_free - shutil.disk_usage(cache).free)
            os.replace(staged, target)
    finally:
        staged.unlink(missing_ok=True)
    report = metadata | {
        "path": str(target),
        "sha256": sha256(target),
        "build_key": key,
        "architecture": platform.machine(),
        "apptainer_version": version,
        "python_version": python_version,
        "squashfs_memory_gib": squashfs_memory_gib,
        "squashfs_processors": squashfs_processors,
        "elapsed_seconds": time.monotonic() - started,
        "scratch_retained_bytes": scratch_bytes,
        "scratch_free_delta_bytes": free_delta,
        **usage,
        "ready": True,
    }
    write(target.with_suffix(".json"), report)
    write(manifest, report)


def broker_args(env: dict, ready: Path, report: Path) -> list[str]:
    checked_image(env["SELFPLAY_WORKER_SIF"], env["SELFPLAY_WORKER_SHA256"])
    config = json.loads(base64.b64decode(env["SELFPLAY_WORKER_CONFIG"]))
    prefix = []
    if config.get("resource_backend") == "slurm":
        prefix = [
            "srun",
            "--export=ALL",
            "--exact",
            "--exclusive",
            "--ntasks=1",
            f"--cpus-per-task={config['cpus']}",
            f"--mem={config['memory_mib']}M",
            "--gres=none",
            "--oom-kill-step=0",
            "--kill-on-bad-exit=1",
        ]
    return prefix + [
        sys.executable,
        "-m",
        "selfplay_opsd.remote_worker",
        "--backend",
        "apptainer",
        "--runtime",
        "apptainer",
        "--image",
        env["SELFPLAY_WORKER_SIF"],
        "--config-json",
        base64.b64decode(env["SELFPLAY_WORKER_CONFIG"]).decode(),
        "--port",
        "0",
        "--concurrency",
        "1",
        "--ready-file",
        str(ready),
        "--report",
        str(report),
    ]


def user_bus_environment(env: dict, directory: Path | None = None) -> dict:
    """Use an existing user-owned systemd bus; never create privileged services."""
    result = dict(env)
    directory = directory or Path(f"/run/user/{os.getuid()}")
    bus = directory / "bus"
    if (
        directory.is_dir()
        and directory.stat().st_uid == os.getuid()
        and bus.is_socket()
        and bus.stat().st_uid == os.getuid()
    ):
        result.setdefault("XDG_RUNTIME_DIR", str(directory))
        result.setdefault("DBUS_SESSION_BUS_ADDRESS", "unix:path=" + str(bus))
    return result


def worker_diagnostics(env: dict) -> dict:
    """Inspect supported setup prerequisites without launching candidates or services."""
    membership = Path("/proc/self/cgroup").read_text()
    relative = next(
        (row.split(":", 2)[2] for row in membership.splitlines() if row.startswith("0::")), None
    )
    groups = []
    if relative is not None:
        root = Path("/sys/fs/cgroup")
        current = root / relative.lstrip("/")
        while current.is_relative_to(root):
            files = {}
            for filename in (
                "cgroup.controllers",
                "cgroup.subtree_control",
                "cpu.max",
                "memory.max",
                "memory.swap.max",
                "pids.max",
            ):
                path = current / filename
                if path.is_file():
                    files[filename] = {
                        "value": path.read_text().strip(),
                        "writable": os.access(path, os.W_OK),
                    }
            groups.append({"path": str(current), "files": files})
            if current == root:
                break
            current = current.parent
    configuration = {}
    for filename in ("/etc/apptainer/apptainer.conf", "/etc/slurm/cgroup.conf"):
        path = Path(filename)
        if path.is_file():
            configuration[filename] = [
                line
                for line in path.read_text().splitlines()
                if line.strip() and not line.lstrip().startswith("#")
            ]
    nsswitch = Path("/etc/nsswitch.conf")
    subid_source = []
    if nsswitch.is_file():
        subid_source = [
            line.strip()
            for line in nsswitch.read_text().splitlines()
            if line.split("#", 1)[0].strip().startswith("subid:")
        ]
    username = pwd.getpwuid(os.getuid()).pw_name

    def subid_file_entries(filename: str) -> list[str]:
        path = Path(filename)
        if not path.is_file():
            return []
        return [
            line.strip()
            for line in path.read_text().splitlines()
            if line.split(":", 1)[0] in {username, str(os.getuid())}
        ]

    bus = Path(f"/run/user/{os.getuid()}/bus")
    return {
        "diagnostic_only": True,
        "ready": False,
        "host": platform.node(),
        "job_id": env["SLURM_JOB_ID"],
        "uid": os.getuid(),
        "kernel": platform.release(),
        "owned_user_bus": bus.is_socket() and bus.stat().st_uid == os.getuid(),
        "cgroup_membership": membership,
        "cgroup_ancestry": groups,
        "configuration": configuration,
        "subid": {
            "nsswitch": subid_source,
            "uid_file_entries": subid_file_entries("/etc/subuid"),
            "gid_file_entries": subid_file_entries("/etc/subgid"),
            "uid_mappings": diagnostic_command(["getent", "subuid", str(os.getuid())], env),
            "gid_mappings": diagnostic_command(["getent", "subgid", str(os.getgid())], env),
        },
        "versions": {
            name: diagnostic_command(args, env)
            for name, args in {
                "apptainer": ["apptainer", "version"],
                "systemd": ["systemctl", "--version"],
                "user_manager": ["systemctl", "--user", "is-system-running"],
                "slurm": ["scontrol", "--version"],
            }.items()
        },
        "next_action": "Obtain YCRC-supported delegation or existing approved service; diagnostics do not establish isolation",
    }


def worker_termination_probe(env: dict) -> dict:
    """Cancel one dedicated CPU step with a live, fixed contained payload."""
    command = [
        "srun",
        "--export=ALL",
        "--exact",
        "--exclusive",
        "--ntasks=1",
        "--cpus-per-task=1",
        "--mem=1024M",
        "--gres=none",
        sys.executable,
        str(Path(env["SELFPLAY_PROJECT"]) / "scripts/worker_feasibility.py"),
        "--hold-worker",
        "--image",
        env["SELFPLAY_WORKER_SIF"],
    ]
    result = {"ready": False, "job_id": env["SLURM_JOB_ID"], "kernel": platform.release()}
    with subprocess.Popen(
        command,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    ) as process:
        selector = selectors.DefaultSelector()
        assert process.stdout is not None
        selector.register(process.stdout, selectors.EVENT_READ)
        try:
            if not selector.select(timeout=30):
                raise ValueError("Termination fixture did not become ready")
            witness = json.loads(process.stdout.readline())
            step = witness["step_id"]
            if (
                not str(step).isdigit()
                or witness["job_id"] != env["SLURM_JOB_ID"]
                or not witness["holding"]
                or len(witness["members"]) < 2
            ):
                raise ValueError("Invalid isolated termination witness")
            result["witness"] = witness
            subprocess.run(
                ["scancel", "--signal=KILL", env["SLURM_JOB_ID"] + "." + step],
                check=True,
                timeout=15,
            )
            _, stderr = process.communicate(timeout=45)
            result["scheduler_stderr"] = stderr[-2000:]
            remaining = []
            for pid, started in witness["members"].items():
                try:
                    fields = Path("/proc", pid, "stat").read_text().rsplit(")", 1)[1].split()
                    if fields[19] == started and fields[0] != "Z":
                        remaining.append(pid)
                except FileNotFoundError:
                    pass
            result["remaining_running"] = remaining
            result["ready"] = not remaining and process.returncode != 0
        except (ValueError, OSError, KeyError, subprocess.TimeoutExpired) as error:
            result["error"] = str(error)
            process.kill()
            process.wait(timeout=15)
        finally:
            selector.close()
    return result


def method_smoke_commands(command: list[str], args: list[str], requested: str) -> list[list[str]]:
    """D requests the full acceptance suite; A/B/C request one fresh method."""
    if requested not in {"A", "B", "C", "D"}:
        raise ValueError("Unknown method smoke selection")
    index = args.index("--config")
    result = []
    for method in "ABC" if requested == "D" else requested:
        selected = list(args)
        # This command has a required positional method, unlike train/pilot.
        selected[index : index + 2] = [method]
        result.append(command + selected)
    return result


def task13_command_args(env: dict) -> list[str]:
    """Keep each diagnostic's checkpoint and sampling flags on its own command."""
    operation, method = env["SELFPLAY_OPERATION"], env["SELFPLAY_METHOD"]
    prefix = ["torchrun", "--standalone", "--nnodes=1", "--nproc-per-node=1"]
    common = [
        "--settings",
        "/workspace/" + env["SELFPLAY_SETTINGS"],
        "--output",
        env["SELFPLAY_OUTPUT"],
    ]
    if operation.startswith("task19-"):
        return (
            ["python", "/workspace/scripts/task19_experiment.py"]
            + common
            + ["--operation", operation.removeprefix("task19-"), "--arm", method]
            + (["--resume", env["SELFPLAY_RESUME"]] if env.get("SELFPLAY_RESUME") else [])
        )
    if operation.startswith(
        ("task21-task25-", "task21-task26-", "task21-task27-", "task21-task28-")
    ):
        _, task, stage = operation.split("-", 2)
        return [
            "python",
            f"/workspace/scripts/{task}_experiment.py",
            "--output",
            env["SELFPLAY_OUTPUT"],
            "--stage",
            stage,
        ]
    if operation.startswith("task21-task24-"):
        stage = operation.removeprefix("task21-task24-")
        script = "task24_experiment" if stage in {"eval", "probe", "offline"} else "task24_train"
        mode = {
            "eval": ["--limit", env.get("SELFPLAY_TASK22_EXPOSURE") or "0"],
            "probe": ["--probe"],
            "offline": ["--offline"],
            "train": ["--train"],
            "calibrate": ["--calibrate"],
        }[stage]
        return [
            "python",
            f"/workspace/scripts/{script}.py",
            "--output",
            env["SELFPLAY_OUTPUT"],
            *mode,
        ]
    if operation == "task21-followup":
        return [
            "python",
            "/workspace/scripts/task23_experiment.py",
            "--output",
            env["SELFPLAY_OUTPUT"],
            "--limit",
            env.get("SELFPLAY_TASK22_EXPOSURE") or "0",
        ]
    if operation.startswith(("task20-", "task21-")):
        checkpoint = env.get("SELFPLAY_TASK20_CHECKPOINT_ITERATION")
        task, stage = operation.split("-", 1)
        return (
            ["python", f"/workspace/scripts/{task}_experiment.py"]
            + common
            + ["--operation", stage, "--arm", method]
            + (["--resume", env["SELFPLAY_RESUME"]] if env.get("SELFPLAY_RESUME") else [])
            + (["--checkpoint-iteration", checkpoint] if checkpoint else [])
            + (
                ["--evaluation-exposure", env["SELFPLAY_TASK22_EXPOSURE"]]
                if env.get("SELFPLAY_TASK22_EXPOSURE")
                else []
            )
        )
    if operation.startswith("task18-"):
        return (
            prefix
            + ["/workspace/scripts/task18_experiment.py"]
            + common
            + [
                "--operation",
                operation.removeprefix("task18-"),
                "--arm",
                method,
                "--seed",
                env["SELFPLAY_SEED"],
            ]
            + (["--resume", env["SELFPLAY_RESUME"]] if env.get("SELFPLAY_RESUME") else [])
        )
    if operation.startswith("task17-"):
        return (
            (["python"] if operation in {"task17-prepare", "task17-replay"} else prefix)
            + ["/workspace/scripts/task17_experiment.py"]
            + common
            + [
                "--operation",
                operation.removeprefix("task17-"),
                "--arm",
                method,
                "--seed",
                env["SELFPLAY_SEED"],
            ]
            + (
                [
                    "--candidates",
                    "/runs/repair-selfplay-2026-task17-interface-v1/replay-input/replay-candidates.json",
                ]
                if operation == "task17-replay"
                else []
            )
            + (["--resume", env["SELFPLAY_RESUME"]] if env.get("SELFPLAY_RESUME") else [])
        )
    if operation == "task14-student":
        args = (
            prefix
            + ["/workspace/scripts/task14_student_probe.py"]
            + common
            + [
                "--edit-protocol",
                "unified_diff" if method in {"A", "C"} else "replace_function_body",
            ]
        )
        if method in {"C", "D"}:
            args += ["--snapshot", "b200"]
        return args
    if operation == "task14-calibrate":
        return (
            prefix
            + ["/workspace/scripts/task14_calibrate.py"]
            + common
            + ["--edit-protocol", "unified_diff" if method == "A" else "replace_function_body"]
        )
    if operation == "task14-proposal-student":
        source = {
            "A": "276931a7445252e963f37b1b",
            "B": "36db89f113049ef37c32b79d",
            "C": "d113371007fb12d958f92ccf",
            "D": "5c34adbea7983c01775ef5a8",
        }[method]
        return (
            prefix
            + ["/workspace/scripts/task14_proposal_student.py"]
            + common
            + ["--source", "/runs/repair-diagnosis-2026-task14-probe-v1/" + source]
        )
    if operation in {"task14-numerical", "task14-numerical-components"}:
        source = {
            "A": "cd5dae1d517b8b78d2535071",
            "B": "6efc9d94e4f5e2e7b0b0fd04",
            "C": "0078cd3bbbb89eb3c5282ddd",
            "D": "bce7b4ed210efe8445488fbd",
        }[method]
        args = (
            prefix
            + ["/workspace/scripts/task14_numerical.py"]
            + common
            + ["--source", "/runs/repair-diagnosis-2026-task14-student-v1/" + source]
        )
        if operation == "task14-numerical-components":
            args += ["--components"]
        return args
    if operation == "task14-static":
        seed = 2000 + int(env["SELFPLAY_ITERATIONS"])
        arm = {"A": "GRPO", "B": "B", "C": "A"}[method]
        return (
            prefix
            + ["/workspace/scripts/task14_static.py"]
            + common
            + [
                "--method",
                arm,
                "--seed",
                str(seed),
                "--control",
                "/workspace/configs/task14-static-control.json",
            ]
        )
    if operation == "task14-counterfactual-replay":
        return prefix + ["/workspace/scripts/task14_counterfactual_replay.py"] + common
    if operation == "task15-freeze":
        return (
            ["python", "/workspace/scripts/freeze_task15.py"]
            + common
            + ["--decision", env["SELFPLAY_DECISION"]]
        )
    if operation == "task15-evaluate":
        args = prefix + [
            "-m",
            "selfplay_opsd.cli",
            "evaluate",
            "--settings",
            "/workspace/" + env["SELFPLAY_SETTINGS"],
            "--config",
            method,
            "--hardware",
            env["SELFPLAY_HARDWARE"],
            "--split",
            env["SELFPLAY_SPLIT"],
            "--seed",
            env["SELFPLAY_SEED"],
        ]
        return args + (
            ["--base"]
            if env.get("SELFPLAY_BASE") == "1"
            else ["--checkpoint", env["SELFPLAY_CHECKPOINT"]]
        )
    if operation == "task15-numerical":
        args = (
            prefix
            + ["/workspace/scripts/task15_numerical.py"]
            + common
            + ["--source", env["SELFPLAY_AUDIT_SOURCE"]]
        )
        if env.get("SELFPLAY_ITERATIONS") == "8":
            args += ["--score-only"]
        return args
    if operation in {"task15-online", "task15-stabilize"}:
        args = (
            prefix
            + ["/workspace/scripts/task15_online.py"]
            + common
            + ["--method", method, "--seed", env["SELFPLAY_SEED"]]
        )
        if operation == "task15-stabilize":
            args += ["--stabilization"]
        else:
            args += ["--freeze", env["SELFPLAY_TASK15_FREEZE"]]
        if env.get("SELFPLAY_RESUME"):
            args += ["--resume", env["SELFPLAY_RESUME"]]
        return args
    if operation == "task14-online":
        return prefix + ["/workspace/scripts/task14_online.py"] + common + ["--method", method]
    if operation == "task14-counterfactual":
        return (
            prefix
            + ["/workspace/scripts/task14_counterfactual.py"]
            + common
            + ["--representation", "unified_diff" if method == "A" else "structured_ast"]
        )
    if operation in {"task13-probe", "task14-probe"}:
        args = (
            prefix
            + ["/workspace/scripts/task13_probe.py"]
            + common
            + [
                "--representation",
                "structured"
                if method == "B" or (operation == "task14-probe" and method == "D")
                else "diff",
            ]
        )
        if env.get("SELFPLAY_CHECKPOINT"):
            args += ["--checkpoint", env["SELFPLAY_CHECKPOINT"]]
        if operation == "task14-probe":
            args += ["--task14"]
            if method in {"C", "D"}:
                args += ["--task14-b200"]
        if env.get("SELFPLAY_ITERATIONS") == "8":
            args += ["--parents", "16", "--slots", "4", "--slot-start", "4"]
        return args
    if operation == "task13-counterfactual":
        if not env.get("SELFPLAY_CHECKPOINT"):
            raise ValueError("Counterfactual checkpoint missing")
        return (
            prefix
            + ["/workspace/scripts/task13_counterfactual.py"]
            + common
            + ["--checkpoint", env["SELFPLAY_CHECKPOINT"]]
        )
    if operation == "task13-model-probe":
        # vLLM owns its single-process distributed initialization. torchrun sets
        # TORCHELASTIC_USE_AGENT_STORE, which makes vLLM connect to a store that
        # does not exist at its independently chosen rendezvous port.
        return (
            ["python", "/workspace/scripts/task13_probe.py"]
            + common
            + [
                "--model-choice",
                "coder7b" if method in {"A", "B"} else "qwen3-8b",
                "--representation",
                "diff" if method in {"A", "C"} else "structured",
            ]
        )
    if operation == "task13-static":
        return prefix + ["/workspace/scripts/task13_static.py"] + common
    if operation == "task13-static-continuation":
        return prefix + ["/workspace/scripts/task13_static_continue.py"] + common
    if operation == "task13-header-replay":
        return ["python", "/workspace/scripts/task13_header_replay.py"] + common
    raise ValueError("Unknown Task 13 allocation operation")


def model_cache_overrides(operation: str) -> dict:
    # Task 19's pinned model and tokenizer have already been qualified from
    # the shared cache. Fail clearly if absent instead of hanging on nodes
    # without outbound Hugging Face access.
    if operation.startswith(("task19-", "task20-", "task21-")):
        result = {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
        if operation.startswith(("task20-", "task21-")) or operation in {
            "task19-pilot",
            "task19-train",
        }:
            result["WANDB_MODE"] = "offline"
        return result
    return {}


def execute(env: dict) -> int:
    operation = env["SELFPLAY_OPERATION"]
    if not operation.startswith(("task19-", "task20-", "task21-")) and operation not in {
        "backend-check",
        "rollout-parity",
        "numerical-audit",
        "proposer-audit",
        "wandb-verify",
        "allocation-check",
        "worker-diagnose",
        "worker-check",
        "runtime-check",
        "train",
        "pilot",
        "method-smoke",
        "protocol-check",
        "protocol-revision",
        "evaluate",
        "diagnose",
        "task13-probe",
        "task14-probe",
        "task14-student",
        "task17-prepare",
        "task17-replay",
        "task17-interface",
        "task17-normalized",
        "task17-calibrate",
        "task17-student",
        "task18-numerical",
        "task18-normalized",
        "task18-native",
        "task18-student",
        "task14-counterfactual",
        "task14-counterfactual-replay",
        "task14-calibrate",
        "task14-numerical",
        "task14-numerical-components",
        "task14-proposal-student",
        "task14-static",
        "task14-online",
        "task15-online",
        "task15-stabilize",
        "task15-evaluate",
        "task15-numerical",
        "task15-freeze",
        "task13-model-probe",
        "task13-header-replay",
        "task13-static",
        "task13-static-continuation",
        "task13-counterfactual",
        "freeze-study",
        "readiness-check",
    }:
        raise ValueError("Unsupported allocation operation")
    uses_worker = operation.startswith(("task19-", "task20-", "task21-")) or operation in {
        "worker-check",
        "runtime-check",
        "train",
        "pilot",
        "method-smoke",
        "protocol-check",
        "protocol-revision",
        "evaluate",
        "diagnose",
        "task13-probe",
        "task14-probe",
        "task14-student",
        "task17-prepare",
        "task17-replay",
        "task17-interface",
        "task17-normalized",
        "task17-calibrate",
        "task17-student",
        "task18-numerical",
        "task18-normalized",
        "task18-native",
        "task18-student",
        "task14-counterfactual",
        "task14-counterfactual-replay",
        "task14-calibrate",
        "task14-numerical",
        "task14-numerical-components",
        "task14-proposal-student",
        "task14-static",
        "task14-online",
        "task15-online",
        "task15-stabilize",
        "task15-evaluate",
        "task15-numerical",
        "task13-model-probe",
        "task13-header-replay",
        "task13-static",
        "task13-static-continuation",
        "task13-counterfactual",
    }
    if uses_worker and not env.get("SELFPLAY_WORKER_SIF"):
        raise ValueError("Generated-code operations require the allocation worker")
    runs = Path(env["SELFPLAY_RUNS"])
    study = env["SELFPLAY_STUDY"]
    study_root = env.get("SELFPLAY_MAIN_STUDY", study.removesuffix("-pilot"))
    pilot_suffix = env.get("SELFPLAY_PILOT_SUFFIX", "-pilot")
    readiness = runs / "readiness" / study_root
    readiness.mkdir(parents=True, exist_ok=True)
    attempt = env["SLURM_JOB_ID"]
    ready = readiness / f"worker-ready-{attempt}.json"
    broker_report = readiness / f"worker-{attempt}.json"
    ready.unlink(missing_ok=True)
    process_env = env | {
        "APPTAINER_CACHEDIR": str(Path(env["SELFPLAY_CACHE"]) / "apptainer"),
        "PYTHONPATH": str(Path.cwd() / "src"),
    }
    # Do not inherit stale worker endpoints or credentials into trusted-only jobs.
    for key in ("SELFPLAY_WORKER_URL", "SELFPLAY_WORKER_TOKEN"):
        process_env.pop(key, None)
    if uses_worker:
        process_env["SELFPLAY_WORKER_TOKEN"] = secrets.token_urlsafe(32)
        process_env = user_bus_environment(process_env)
    runtime_directory = Path(f"/run/user/{os.getuid()}")
    write(
        readiness / f"node-environment-{attempt}.json",
        {
            "job_id": attempt,
            "host": platform.node(),
            "uid": os.getuid(),
            "user_runtime_directory_exists": runtime_directory.is_dir(),
            "user_bus_socket_exists": (runtime_directory / "bus").is_socket(),
            "dbus_session_bus_address_set": bool(process_env.get("DBUS_SESSION_BUS_ADDRESS")),
            "cgroups_v2": Path("/sys/fs/cgroup/cgroup.controllers").exists(),
        },
    )
    if operation == "worker-diagnose":
        write(readiness / f"worker-diagnostics-{attempt}.json", worker_diagnostics(process_env))
        # Fixed trusted CPU fixtures only. This does not enable candidate execution
        # or publish worker readiness. No nested cgroup configuration is attempted.
        if env.get("SELFPLAY_WORKER_SIF"):
            checked_image(env["SELFPLAY_WORKER_SIF"], env["SELFPLAY_WORKER_SHA256"])
            result = subprocess.run(
                [
                    "srun",
                    "--exact",
                    "--exclusive",
                    "--ntasks=1",
                    "--cpus-per-task=1",
                    "--mem=1024M",
                    "--gres=none",
                    "--time=00:03:00",
                    sys.executable,
                    str(Path(env["SELFPLAY_PROJECT"]) / "scripts/worker_feasibility.py"),
                    "--image",
                    env["SELFPLAY_WORKER_SIF"],
                    "--output",
                    str(readiness / f"worker-feasibility-{attempt}.json"),
                ],
                env=process_env,
                check=False,
                timeout=240,
            )
            if result.returncode:
                return result.returncode
            memory = subprocess.run(
                [
                    "srun",
                    "--export=ALL",
                    "--exact",
                    "--exclusive",
                    "--ntasks=1",
                    "--cpus-per-task=1",
                    "--mem=1024M",
                    "--gres=none",
                    "--time=00:01:00",
                    sys.executable,
                    str(Path(env["SELFPLAY_PROJECT"]) / "scripts/worker_feasibility.py"),
                    "--resource-oom",
                ],
                env=process_env,
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            write(
                readiness / f"worker-memory-{attempt}.json",
                {
                    "diagnostic_only": True,
                    "ready": False,
                    "exit_code": memory.returncode,
                    "stdout": memory.stdout,
                    "stderr": memory.stderr,
                    "memory_enforcement_observed": memory.returncode != 0
                    and "oom_kill" in memory.stderr.lower()
                    and "bounded OOM witness" in memory.stdout,
                },
            )
            return 0
        return 0
    if operation == "worker-check":
        initial_report = readiness / f"worker-preflight-{attempt}.json"
        status = subprocess.run(
            broker_args(process_env, ready, initial_report) + ["--check-only"],
            env=process_env,
            check=False,
        ).returncode
        preflight = json.loads(initial_report.read_text()) if initial_report.is_file() else {}
        if status and not (
            preflight.get("ready") and preflight.get("checks", {}).get("oom_candidate_cleanup")
        ):
            if preflight:
                write(readiness / "worker.json", preflight)
            return status
        proof = worker_termination_probe(process_env)
        write(readiness / f"worker-termination-{attempt}.json", proof)
        report = preflight
        report["preflight_srun_exit_code"] = status
        report["termination_proof"] = proof
        report["checks"]["allocation_termination_cleanup"] = proof["ready"]
        report["ready"] = report["ready"] and proof["ready"]
        write(readiness / "worker.json", report)
        return 0 if report["ready"] else 1
    checked_image(env["SELFPLAY_TRAINER_SIF"], env["SELFPLAY_TRAINER_SHA256"])
    broker = None
    try:
        if uses_worker:
            broker = subprocess.Popen(
                broker_args(process_env, ready, broker_report), env=process_env
            )
            for _ in range(180):
                if ready.exists():
                    process_env["SELFPLAY_WORKER_URL"] = json.loads(ready.read_text())["url"]
                    break
                if broker.poll() is not None:
                    raise RuntimeError(
                        "Allocation worker isolation/startup failed; inspect worker report"
                    )
                time.sleep(0.5)
            else:
                raise RuntimeError("Allocation worker startup timed out")
        stop = (
            runs
            / study
            / f"{env['SELFPLAY_METHOD']}-seed{env['SELFPLAY_SEED']}"
            / "state"
            / f"stop_requested.{attempt}"
        )
        if operation in {"task13-static", "task13-static-continuation"}:
            stop = readiness / f"task13-static-stop-{attempt}"

        def request_stop(*_):
            stop.parent.mkdir(parents=True, exist_ok=True)
            stop.touch()

        for sig in (signal.SIGUSR1, signal.SIGTERM):
            signal.signal(sig, request_stop)
        overrides = {
            "SELFPLAY_MAIN_STUDY": study_root,
            "SELFPLAY_PILOT_SUFFIX": pilot_suffix,
            "SELFPLAY_GPU_TYPE": env.get("SELFPLAY_GPU_TYPE", "h100"),
            "SELFPLAY_DATA_ROOT": "/data/prepared",
            "SELFPLAY_OUTPUT_ROOT": "/runs",
            "PYTHONPATH": "/workspace/src",
            "HF_HOME": "/cache/huggingface",
            "TOKENIZERS_PARALLELISM": "false",
            "OMP_NUM_THREADS": "1",
            "SELFPLAY_IMAGE_DIGEST": env["SELFPLAY_TRAINER_SHA256"],
            "SELFPLAY_STOP_FILE": "/runs/" + str(stop.relative_to(runs)),
            "SELFPLAY_VALIDATION_REPORT": f"/runs/readiness/{study_root}/validation.json",
            "SELFPLAY_ALLOCATED_GPU_COUNT": env["SELFPLAY_GPU_COUNT"],
            "SELFPLAY_STOP_AFTER_ITERATION": env.get("SELFPLAY_STOP_AFTER_ITERATION", "0"),
        }
        overrides.update(model_cache_overrides(operation))
        if operation.startswith(("task20-", "task21-")) or operation in {
            "task19-pilot",
            "task19-train",
        }:
            write(
                runs
                / env["SELFPLAY_OUTPUT"].removeprefix("/runs/")
                / "state"
                / f"telemetry-transport-{attempt}.json",
                {"mode": "offline", "allocation": attempt, "sync": "deferred"},
            )
        if int(env["SELFPLAY_GPU_COUNT"]) == 0:
            # CPU validation/freeze read the target experiment configuration;
            # they do not instantiate a GPU policy. Do not claim that the target
            # hardware profile itself has been allocated zero GPUs.
            overrides.pop("SELFPLAY_ALLOCATED_GPU_COUNT")
        worker_config = json.loads(base64.b64decode(env.get("SELFPLAY_WORKER_CONFIG", "e30=")))
        scoped_worker = uses_worker and worker_config.get("resource_backend") == "slurm"
        if scoped_worker:
            overrides["SLURM_CPUS_PER_TASK"] = str(
                int(env["SELFPLAY_ALLOCATION_CPUS"]) - worker_config["cpus"]
            )
        for key in (
            "SELFPLAY_WORKER_TOKEN",
            "SELFPLAY_WORKER_URL",
            "SELFPLAY_WORKER_SHA256",
            "SELFPLAY_WORKER_SETUP_ID",
            "WANDB_API_KEY",
            "WANDB_ENTITY",
            "CUDA_VISIBLE_DEVICES",
            "SLURM_JOB_ID",
            "SLURM_CPUS_PER_TASK",
            "SLURM_JOB_GPUS",
            "SLURM_JOB_ACCOUNT",
            "SLURM_JOB_END_TIME",
            "SELFPLAY_TASK19_RUN_ID",
            "SELFPLAY_TASK19_COMMIT",
        ):
            if key in process_env and key not in overrides:
                overrides[key] = process_env[key]
        process_env.update({"APPTAINERENV_" + k: v for k, v in overrides.items()})
        gpu_count = int(env["SELFPLAY_GPU_COUNT"])
        allocation_report = readiness / f"gpu-allocation-{attempt}.json"
        devices = allocated_gpus(process_env, allocation_report) if gpu_count else []
        if gpu_count:
            process_env["APPTAINERENV_CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        args = (
            ["torchrun", "--standalone", "--nnodes=1", f"--nproc-per-node={gpu_count}", "-m"]
            if gpu_count
            else ["python", "-m"]
        )
        args += [
            "selfplay_opsd.cli",
            operation,
            "--settings",
            "/workspace/" + env["SELFPLAY_SETTINGS"],
        ]
        if operation.startswith(("task19-", "task20-", "task21-")) or operation in {
            "task13-probe",
            "task14-probe",
            "task14-student",
            "task17-prepare",
            "task17-replay",
            "task17-interface",
            "task17-normalized",
            "task17-calibrate",
            "task17-student",
            "task18-numerical",
            "task18-normalized",
            "task18-native",
            "task18-student",
            "task14-counterfactual",
            "task14-counterfactual-replay",
            "task14-calibrate",
            "task14-numerical",
            "task14-numerical-components",
            "task14-proposal-student",
            "task14-static",
            "task14-online",
            "task15-online",
            "task15-stabilize",
            "task15-evaluate",
            "task15-numerical",
            "task15-freeze",
            "task13-counterfactual",
            "task13-model-probe",
            "task13-header-replay",
            "task13-static",
            "task13-static-continuation",
        }:
            args = task13_command_args(env)
        if operation in {
            "train",
            "pilot",
            "method-smoke",
            "protocol-check",
            "evaluate",
            "diagnose",
        }:
            args += ["--config", env["SELFPLAY_METHOD"], "--hardware", env["SELFPLAY_HARDWARE"]]
        if operation in {"train", "pilot"} and env.get("SELFPLAY_RESUME"):
            args += ["--resume", env["SELFPLAY_RESUME"]]
        if operation == "pilot":
            args += ["--iterations", env["SELFPLAY_ITERATIONS"]]
        if operation in {
            "backend-check",
            "rollout-parity",
            "numerical-audit",
            "proposer-audit",
            "wandb-verify",
            "diagnose",
        }:
            args += ["--output", env["SELFPLAY_OUTPUT"]]
        if operation in {
            "backend-check",
            "rollout-parity",
            "numerical-audit",
            "proposer-audit",
            "readiness-check",
        }:
            args += ["--hardware", env["SELFPLAY_HARDWARE"]]
        if operation == "backend-check" and env.get("SELFPLAY_REFERENCE"):
            args += ["--reference", env["SELFPLAY_REFERENCE"]]
        if operation == "evaluate":
            args += [
                "--split",
                env["SELFPLAY_SPLIT"],
                "--endpoint",
                env["SELFPLAY_ENDPOINT"],
                "--protocol",
                "frozen",
            ]
            args += (
                ["--base"]
                if env.get("SELFPLAY_BASE") == "1"
                else ["--checkpoint", env["SELFPLAY_CHECKPOINT"]]
            )
        if operation == "diagnose":
            args += ["--checkpoint", env["SELFPLAY_CHECKPOINT"]]
        if operation == "freeze-study":
            args += [
                "--pilot-report",
                f"/runs/{study_root}{pilot_suffix}/D-seed{env['SELFPLAY_SEED']}/pilot_report.json",
            ]
        cache = env["SELFPLAY_CACHE"]
        Path(cache).mkdir(parents=True, exist_ok=True)
        command = ["apptainer", "exec"] + (["--nv"] if gpu_count else [])
        command += [
            "--containall",
            "--cleanenv",
            "--bind",
            env["SELFPLAY_PROJECT"] + ":/workspace:ro",
            "--bind",
            str(runs) + ":/runs",
            "--bind",
            cache + ":/cache/huggingface",
            "--pwd",
            "/workspace",
            env["SELFPLAY_TRAINER_SIF"],
        ]
        if operation not in {"backend-check", "allocation-check"}:
            command[2:2] = ["--bind", env["SELFPLAY_DATA"] + ":/data/prepared:ro"]
        if scoped_worker:
            # Reserve the worker step independently; never let the trainer step
            # consume the CPUs/memory needed by its broker or future candidates.
            command = [
                "srun",
                "--export=ALL",
                "--exact",
                "--exclusive",
                "--ntasks=1",
                f"--cpus-per-task={overrides['SLURM_CPUS_PER_TASK']}",
                f"--mem={int(env['SELFPLAY_ALLOCATION_MEMORY_MIB']) - worker_config['memory_mib']}M",
                f"--gpus={env['SELFPLAY_GPU_TYPE']}:{gpu_count}" if gpu_count else "--gres=none",
                "--kill-on-bad-exit=1",
            ] + command
        if gpu_count:
            verify_container_gpus(command, process_env, devices, allocation_report)
        if operation == "allocation-check":
            sys.path.insert(0, str(Path(env["SELFPLAY_PROJECT"]) / "src"))
            from selfplay_opsd.worker_runtime import allocation_fingerprint

            write(
                readiness / f"allocation-{env['SELFPLAY_HARDWARE']}.json",
                json.loads(allocation_report.read_text())
                | {
                    "execution_commit": Path(env["SELFPLAY_PROJECT"]).name,
                    "allocation_code_hash": allocation_fingerprint(Path(__file__)),
                    "gpu_type": env["SELFPLAY_GPU_TYPE"],
                    "gpu_count": gpu_count,
                },
            )
            return 0
        with (
            sampled_device_usage(readiness / f"resource-samples-{attempt}.jsonl", devices),
            allocation_telemetry(env),
        ):
            if operation == "method-smoke":
                # Separate processes provide fresh model, RNG and optimizer initialization.
                status = 0
                for method_command in method_smoke_commands(command, args, env["SELFPLAY_METHOD"]):
                    if stop.exists():
                        return 75
                    status = subprocess.run(method_command, env=process_env, check=False).returncode
                    if status:
                        break
            else:
                status = subprocess.run(command + args, env=process_env, check=False).returncode
        if status == 0 and operation == "wandb-verify":
            verification_path = (
                runs / env["SELFPLAY_OUTPUT"].removeprefix("/runs/") / "wandb-verification.json"
            )
            first = json.loads(verification_path.read_text())
            # A separate CLI process validates the SDK's cross-process resume.
            status = subprocess.run(
                command + args + ["--run-id", first["run_id"], "--sequence", "2"],
                env=process_env,
                check=False,
            ).returncode
            if status == 0:
                write(
                    readiness / "wandb-verification.json", json.loads(verification_path.read_text())
                )
        if status == 0 and operation == "freeze-study":
            command_report = [
                "python",
                "-m",
                "selfplay_opsd.cli",
                "readiness-check",
                "--settings",
                "/workspace/" + env["SELFPLAY_SETTINGS"],
                "--hardware",
                env["SELFPLAY_HARDWARE"],
            ]
            status = subprocess.run(
                command + command_report, env=process_env, check=False
            ).returncode
        return status
    finally:
        if broker:
            broker.terminate()
            try:
                broker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                broker.kill()
                broker.wait()
        ready.unlink(missing_ok=True)


def main():
    env = dict(os.environ)
    if env["SELFPLAY_OPERATION"] == "image-build":
        source_image(env)
    elif env["SELFPLAY_OPERATION"] == "image-convert":
        convert(env)
    else:
        outcome = {
            "job_id": env["SLURM_JOB_ID"],
            "operation": env["SELFPLAY_OPERATION"],
            "state": "running",
            "failure_category": None,
        }
        root = (
            Path(env["SELFPLAY_RUNS"])
            / "readiness"
            / env.get("SELFPLAY_MAIN_STUDY", env["SELFPLAY_STUDY"])
        )
        report = root / f"attempt-{env['SLURM_JOB_ID']}.json"
        write(report, outcome)
        try:
            status = execute(env)
            outcome.update(state="passed" if status == 0 else "failed", exit_code=status)
        except Exception as error:
            outcome.update(state="failed", error=str(error), failure_category="application")
            allocation = root / f"gpu-allocation-{env['SLURM_JOB_ID']}.json"
            if allocation.is_file() and not json.loads(allocation.read_text()).get("ready"):
                outcome["failure_category"] = "allocation"
            elif "worker" in str(error).lower():
                outcome["failure_category"] = "worker"
            raise
        finally:
            write(report, outcome)
        raise SystemExit(status)


if __name__ == "__main__":
    main()
