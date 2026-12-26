"""Preserve committed historical checkpoints and traces independently of trainer pruning."""

import argparse
import base64
import concurrent.futures
import hashlib
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def retain_commits(out: Path, *, write_progress: bool = False) -> None:
    diagnostics = out / "diagnostics"
    progress = diagnostics / "diagnostics.json"
    if not progress.is_file():
        return
    report = read(progress)
    frozen = read(diagnostics / "frozen.json")
    identity = frozen["study_identity"]
    training = diagnostics / "training"
    retained = out / "retained"
    retained.mkdir(exist_ok=True, mode=0o700)
    for index, update in enumerate(report["updates"]):
        name = f"{update['iteration']:06d}"
        target = retained / name
        if target.is_dir():
            continue
        checkpoint = training / "checkpoints" / name
        commits = read(checkpoint / "complete.json")["files"]
        metadata = read(checkpoint / "metadata.json")
        batch = training / "batches" / f"{name}.json"
        trace = training / "iterations" / f"{name}.json"
        if (
            set(commits) != {"metadata.json", "state.pt"}
            or metadata["identity"] != identity
            or metadata["episodes"] != update["attempted_episodes"]
            or metadata["batch"] != {"path": batch.name, "sha256": sha(batch)}
            or read(trace)["metrics"] != update
        ):
            raise ValueError("Committed batch or checkpoint identity differs")
        pending = retained / f".{name}.pending"
        pending.mkdir(mode=0o700)
        for source in (
            checkpoint / "complete.json",
            checkpoint / "metadata.json",
            checkpoint / "state.pt",
            batch,
        ):
            os.link(source, pending / source.name)
        os.link(trace, pending / "trace.json")
        if write_progress:
            receipt = {
                "frozen": frozen,
                "diagnostics": report
                | {
                    "episodes": metadata["episodes"],
                    "iteration": update["iteration"],
                    "snapshot": metadata["snapshot"],
                    "complete": metadata["episodes"] == frozen["endpoint"],
                    "marker_sha256": sha(checkpoint / "complete.json"),
                    "updates": report["updates"][: index + 1],
                },
            }
            (pending / "commit.json").write_text(json.dumps(receipt, allow_nan=False))
        pending.rename(target)


def publish_commit(checkpoint: Path, bucket: str, prefix: str) -> None:
    """Write a finalized backup of one commit while the next update runs."""
    from archive_online_traces import s3

    if not re.fullmatch(r"research/diagnostics/[A-Za-z0-9_-]+", prefix):
        raise ValueError("Unexpected commit backup prefix")
    prefix = f"{prefix}-commit-{checkpoint.name}"
    with tempfile.TemporaryDirectory(dir=checkpoint.parent) as spool:
        state = Path(spool)
        source = read(checkpoint / "commit.json")
        diagnostics = source["diagnostics"]
        batch = checkpoint / f"{checkpoint.name}.json"
        output = state / "checkpoint-receipt.json"
        subprocess.run(
            [
                "bash",
                "scripts/archive_replay_checkpoint.sh",
                str(checkpoint),
                diagnostics["marker_sha256"],
                bucket,
                prefix,
                str(output),
                str(batch),
            ],
            check=True,
            timeout=300,
        )
        diagnostics["durable_checkpoint"] = read(output)
        for name in ("trace.json", "commit.json"):
            file = checkpoint / name
            if name == "commit.json":
                file = state / name
                file.write_text(json.dumps(source, allow_nan=False))
            checksum = base64.b64encode(bytes.fromhex(sha(file))).decode()
            args = ("--bucket", bucket, "--key", f"{prefix}/{name}")
            put = s3(
                "put-object",
                *args,
                "--body",
                str(file),
                "--if-none-match",
                "*",
                "--server-side-encryption",
                "AES256",
                "--checksum-sha256",
                checksum,
                timeout=45,
            )
            head = s3(
                "head-object",
                *args,
                "--version-id",
                put["VersionId"],
                "--checksum-mode",
                "ENABLED",
                timeout=35,
            )
            if (
                put["VersionId"] in (None, "", "null")
                or head["VersionId"] != put["VersionId"]
                or head["ChecksumSHA256"] != checksum
                or head["ContentLength"] != file.stat().st_size
                or head["ServerSideEncryption"] != "AES256"
            ):
                raise ValueError("Committed archive receipt verification failed")
            if name == "trace.json":
                source["trace"] = {
                    "bucket": bucket,
                    "key": f"{prefix}/{name}",
                    "version": head["VersionId"],
                    "sha256_base64": checksum,
                    "bytes": head["ContentLength"],
                }


def capture(command: list[str], out: Path, env: dict | None = None) -> int:
    settings = os.environ if env is None else env
    publish = settings.get("SELFPLAY_STAGE_COMMIT_ARCHIVES") == "1"
    uploads = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:

        def preserve() -> None:
            retain_commits(out, write_progress=publish)
            if publish:
                for path in sorted((out / "retained").glob("[0-9]*")):
                    if path not in uploads:
                        uploads[path] = pool.submit(
                            publish_commit,
                            path,
                            settings["REPLAY_RESULTS_BUCKET"],
                            settings["REPLAY_RESULTS_PREFIX"],
                        )

        with subprocess.Popen(command, env=env) as trainer:
            while trainer.poll() is None:
                preserve()
                try:
                    trainer.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    continue
            preserve()
        for path, upload in uploads.items():
            try:
                upload.result()
            except (
                subprocess.CalledProcessError,
                subprocess.TimeoutExpired,
                OSError,
                ValueError,
            ) as error:
                print(
                    f"Progress backup for commit {path.name} failed ({type(error).__name__})",
                    file=sys.stderr,
                )
        return trainer.returncode


def stage_archive(out: Path, target: Path) -> None:
    """Archive earlier commits and all traces; the final checkpoint is uploaded separately."""
    retain_commits(out)
    report = read(out / "diagnostics/diagnostics.json")
    retained = out / "retained"
    updates = report["updates"]
    final = f"{report['iteration']:06d}"
    names = [f"{row['iteration']:06d}" for row in updates]
    expected = [f"{i:06d}" for i in range(report["start_iteration"] + 1, report["iteration"] + 1)]
    if not names or names != expected:
        raise ValueError("Training segment has missing or duplicate updates")
    with tarfile.open(target, "x", format=tarfile.USTAR_FORMAT) as archive:
        for name, update in zip(names, updates, strict=True):
            source = retained / name
            files = read(source / "complete.json")["files"]
            record = read(source / "trace.json")
            if record["metrics"] != update:
                raise ValueError("Retained training trace differs")
            members = ["trace.json", "complete.json"]
            if name == final:
                if sha(source / "complete.json") != report["marker_sha256"]:
                    raise ValueError("Final checkpoint marker differs")
            else:
                if any(sha(source / member) != digest for member, digest in files.items()):
                    raise ValueError("An earlier checkpoint payload differs")
                batch = f"{name}.json"
                if record["batch"] != {"path": batch, "sha256": sha(source / batch)}:
                    raise ValueError("Retained behavior batch differs")
                members.extend(["state.pt", "metadata.json", batch])
            for member in members:
                archive.add(source / member, arcname=f"{name}/{member}", recursive=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("capture", "archive"))
    parser.add_argument("out", type=Path)
    parser.add_argument("arguments", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.mode == "capture":
        sys.exit(capture(args.arguments, args.out))
    if len(args.arguments) != 1:
        parser.error("Archive mode takes a single output path")
    stage_archive(args.out, Path(args.arguments[0]))
