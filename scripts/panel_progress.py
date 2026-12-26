"""Observe the pinned evaluator's atomic snapshots without touching model execution."""

import base64
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path


def publish(data: dict, name: str) -> None:
    path = Path("work") / name
    body = json.dumps(data, allow_nan=False).encode()
    path.write_bytes(body)
    sha = base64.b64encode(hashlib.sha256(body).digest()).decode()
    args = [
        "--bucket",
        os.environ["REPLAY_RESULTS_BUCKET"],
        "--key",
        f"{os.environ['REPLAY_RESULTS_PREFIX']}/progress/{name}",
    ]
    subprocess.run(
        [
            "aws",
            "s3api",
            "put-object",
            *args,
            "--body",
            str(path),
            "--server-side-encryption",
            "AES256",
            "--if-none-match",
            "*",
            "--checksum-sha256",
            sha,
        ],
        check=True,
        timeout=35,
        stdout=subprocess.DEVNULL,
    )
    proof = json.loads(
        subprocess.check_output(
            ["aws", "s3api", "head-object", *args, "--checksum-mode", "ENABLED"], timeout=20
        )
    )
    if (
        not proof.get("VersionId")
        or proof["ChecksumSHA256"] != sha
        or proof["ContentLength"] != len(body)
    ):
        raise ValueError("Panel progress checksum mismatch")


def monitor() -> None:
    root = Path("work/diagnostics")
    start = time.monotonic()
    frozen = None
    last = 0
    stats = []
    cache_receipt = Path("model-cache-receipt.json")
    model_stage = None
    if cache_receipt.is_file():
        cached = json.loads(cache_receipt.read_text())
        model_stage = {key: cached[key] for key in ("revision", "bytes", "seconds", "downloaded")}
    while True:
        done = Path("work/finished").exists()
        try:
            values = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                timeout=4,
                text=True,
            )
            stats.append([round(time.monotonic() - start, 2), *map(int, values.split(","))])
        except (ValueError, subprocess.SubprocessError, OSError):
            pass
        if frozen is None and (root / "frozen.json").is_file():
            frozen = json.loads((root / "frozen.json").read_text())
            setup = time.monotonic() - start
        if frozen and (root / "diagnostics.json").is_file():
            report = json.loads((root / "diagnostics.json").read_text())
            n = len(report["rows"])
            if n > last:
                elapsed = time.monotonic() - start
                if last == 0:
                    load = elapsed - setup - sum(row["wall_seconds"] for row in report["rows"])
                publish(
                    dict(
                        frozen=frozen,
                        diagnostics=report,
                        elapsed=elapsed,
                        setup=setup,
                        estimated_load_seconds=load,
                        cpu_model_stage=model_stage,
                        gpu_seconds_utilization_mib=stats,
                    ),
                    f"{n:03d}.json",
                )
                last = n
        if done:
            return
        time.sleep(3)


if __name__ == "__main__":
    monitor()
