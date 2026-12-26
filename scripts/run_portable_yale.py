"""Run one bounded historical segment in an existing Yale L40S allocation."""

import argparse
import base64
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

from hpc_job import allocated_gpus, broker_args, user_bus_environment, verify_container_gpus
from retain_portable_checkpoints import capture, read, sha


def run(args: argparse.Namespace) -> int:
    root = args.stage.resolve(strict=True)
    launch = read(args.authorization)
    manifest = read(root / "manifest.json")
    if (
        not (root / "inputs-verified").is_file()
        or launch["seed"] != manifest["seed"]
        or launch["arm"] != args.arm
        or launch["segment_seconds"] != args.segment_seconds
        or launch["updates"] != args.updates
        or launch["resume_sha256"] != args.resume_sha256
        or launch["manifest_sha256"] != sha(root / "manifest.json")
    ):
        raise ValueError("The segment does not match the authorized inputs")
    images = read(root / "image-pins.json")
    trainer, worker = (images[name]["path"] for name in ("trainer", "worker"))
    data, cache = (Path(launch[name]).resolve(strict=True) for name in ("data", "cache"))
    config = read(root / "input/configs/task21-main.json")["sandbox"]
    if (config["resource_backend"], config["process_policy"]) != ("slurm", "single_process"):
        raise ValueError("The frozen experiment requires an isolated Slurm CPU worker")
    if args.resume_sha256 and sha(root / "input/resume/complete.json") != args.resume_sha256:
        raise ValueError("The staged resume marker differs")
    out = args.results / f"job-{os.environ['SLURM_JOB_ID']}"
    out.mkdir(mode=0o700)
    report = out / "allocated-gpu.json"
    env = user_bus_environment(dict(os.environ))
    env.update(
        PYTHONPATH=str(root / "src"),
        SELFPLAY_GPU_COUNT="1",
        SELFPLAY_TRAINER_SHA256=images["trainer"]["sha256"],
        SELFPLAY_WORKER_SHA256=images["worker"]["sha256"],
        SELFPLAY_WORKER_SIF=worker,
        SELFPLAY_WORKER_TOKEN=secrets.token_urlsafe(32),
        SELFPLAY_WORKER_CONFIG=base64.b64encode(json.dumps(config).encode()).decode(),
    )
    devices = allocated_gpus(env, report)
    image = [
        "apptainer",
        "exec",
        "--nv",
        "--containall",
        "--cleanenv",
        "--bind",
        f"{root}:/workspace:ro,{root}/input:/input:ro,{data}:/data/prepared:ro,"
        f"{cache}:/cache/huggingface,{out}:/runs",
        "--pwd",
        "/workspace",
        trainer,
    ]
    verify_container_gpus(image, env, devices, report)
    if [row["name"] for row in read(report)["visible"]] != ["NVIDIA L40S"]:
        raise ValueError("Expected exactly one L40S")
    ready = out / "worker-ready.json"
    with (out / "worker.log").open("x") as log:
        broker = subprocess.Popen(
            broker_args(env, ready, out / "worker-report.json"),
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            deadline = time.monotonic() + 90
            while not ready.is_file():
                if broker.poll() is not None or time.monotonic() >= deadline:
                    raise RuntimeError("Isolated CPU worker failed to start")
                time.sleep(1)
            env.update(
                APPTAINERENV_SELFPLAY_WORKER_URL=read(ready)["url"],
                APPTAINERENV_SELFPLAY_WORKER_TOKEN=env["SELFPLAY_WORKER_TOKEN"],
                APPTAINERENV_SELFPLAY_IMAGE_DIGEST=env["SELFPLAY_TRAINER_SHA256"],
                APPTAINERENV_SELFPLAY_WORKER_SHA256=env["SELFPLAY_WORKER_SHA256"],
                APPTAINERENV_PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
                APPTAINERENV_PYTHONPATH="/workspace/src",
                APPTAINERENV_HF_HOME="/cache/huggingface",
                APPTAINERENV_HF_HUB_OFFLINE="1",
            )
            command = [
                "srun",
                "--export=ALL",
                "--exact",
                "--exclusive",
                "--ntasks=1",
                "--cpus-per-task=5",
                "--mem=47G",
                "--gpus=l40s:1",
                "--kill-on-bad-exit=1",
                *image,
                "/opt/task19/.venv/bin/python",
                "scripts/run_portable_online.py",
                "--root",
                "/input",
                "--manifest",
                "/workspace/manifest.json",
                "--data",
                "/data/prepared",
                "--output",
                "/runs/diagnostics",
                "--device-evidence",
                "/workspace/device-evidence",
                "--device-evidence-sha256",
                sha(root / "device-evidence/diagnostic.json"),
                "--objective",
                args.arm,
                "--protocol",
                "/workspace/study-protocol.json",
                "--protocol-sha256",
                sha(root / "study-protocol.json"),
                "--updates",
                str(args.updates),
                "--segment-seconds",
                str(args.segment_seconds),
            ]
            if args.resume_sha256:
                command += ["--resume", "/input/resume", "--resume-sha256", args.resume_sha256]
            return capture(command, out, env)
        finally:
            if broker.poll() is None:
                broker.terminate()
                try:
                    broker.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    broker.kill()
                    broker.wait()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage", "authorization", "results"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--arm", choices=("B", "UG"), required=True)
    parser.add_argument("--updates", type=int, choices=range(1, 4), required=True)
    parser.add_argument("--segment-seconds", type=int, required=True)
    parser.add_argument("--resume-sha256")
    args = parser.parse_args()
    if args.segment_seconds <= 0:
        parser.error("The next-update window must be positive")
    os.umask(0o077)
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
