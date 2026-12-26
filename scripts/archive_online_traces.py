"""Archive every committed behavior batch in a portable training segment."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import subprocess
import tarfile
import tempfile
from pathlib import Path


def read(path: Path) -> dict:
    return json.loads(path.read_bytes())


def sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def archive(segment: Path, target: Path) -> None:
    report = read(segment / "diagnostics.json")
    frozen = read(segment / "frozen.json")
    iterations = tuple(range(report["start_iteration"] + 1, report["iteration"] + 1))
    if not iterations or len(iterations) != len(report["updates"]):
        raise ValueError("Segment report and iteration range disagree")
    with tarfile.open(target, "w", format=tarfile.USTAR_FORMAT) as bundle:
        for index, i in enumerate(iterations):
            name = f"{i:06d}.json"
            record = segment / "training" / "iterations" / name
            batch = segment / "training" / "batches" / name
            if any(not file.is_file() or file.is_symlink() for file in (record, batch)):
                raise ValueError(f"Missing training evidence at iteration {i}")
            row = read(record)
            if (
                row["iteration"] != i
                or row["identity"] != frozen["study_identity"]
                or row["metrics"] != report["updates"][index]
                or row["batch"] != {"path": name, "sha256": sha(batch)}
            ):
                raise ValueError(f"Committed iteration and behavior batch disagree at {i}")
            bundle.add(record, arcname=f"iterations/{name}", recursive=False)
            bundle.add(batch, arcname=f"batches/{name}", recursive=False)


def s3(*args: str, timeout: int) -> dict:
    output = subprocess.run(
        ["aws", "s3api", *args], check=True, capture_output=True, text=True, timeout=timeout
    )
    return json.loads(output.stdout)


def publish(
    segment: Path, bucket: str, prefix: str, receipt: Path, *, retained: bool = False
) -> None:
    if not re.fullmatch(r"research/diagnostics/[a-zA-Z0-9_-]+", prefix) or receipt.exists():
        raise ValueError("Use a new receipt and a single allocated results prefix")
    with tempfile.TemporaryDirectory(dir=receipt.parent) as directory:
        path = Path(directory) / "traces.tar"
        if retained:
            from retain_portable_checkpoints import stage_archive

            stage_archive(segment.parent, path)
        else:
            archive(segment, path)
        size = path.stat().st_size
        if not 0 < size <= 5_000_000_000:
            raise ValueError("Segment trace archive exceeds the single-object transfer limit")
        checksum = base64.b64encode(bytes.fromhex(sha(path))).decode()
        filename = "retained-checkpoints.tar" if retained else "training-traces.tar"
        key = f"{prefix}/{filename}"
        address = ("--bucket", bucket, "--key", key)
        put = s3(
            "put-object",
            *address,
            "--body",
            str(path),
            "--if-none-match",
            "*",
            "--server-side-encryption",
            "AES256",
            "--checksum-sha256",
            checksum,
            timeout=240,
        )
        version = put["VersionId"]
        head = s3(
            "head-object",
            *address,
            "--version-id",
            version,
            "--checksum-mode",
            "ENABLED",
            timeout=45,
        )
        if (
            not version
            or version == "null"
            or head["VersionId"] != version
            or head["ChecksumSHA256"] != checksum
            or head["ContentLength"] != size
            or head["ServerSideEncryption"] != "AES256"
        ):
            raise ValueError("S3 trace archive verification failed")
        data = {
            "bucket": bucket,
            "key": key,
            "version": version,
            "bytes": size,
            "sha256_base64": checksum,
        }
        temporary = Path(directory) / "receipt"
        temporary.write_text(json.dumps(data) + "\n")
        temporary.rename(receipt)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("segment", type=Path)
    parser.add_argument("bucket")
    parser.add_argument("prefix")
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--retained-checkpoints", action="store_true")
    args = parser.parse_args()
    publish(
        args.segment, args.bucket, args.prefix, args.receipt, retained=args.retained_checkpoints
    )


if __name__ == "__main__":
    main()
