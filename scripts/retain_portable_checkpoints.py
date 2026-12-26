"""Preserve committed historical checkpoints and traces independently of trainer pruning."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tarfile
from pathlib import Path


def sha(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def retain_commits(out: Path) -> None:
    diagnostics = out / "diagnostics"
    progress = diagnostics / "diagnostics.json"
    if not progress.is_file():
        return
    report = read(progress)
    identity = read(diagnostics / "frozen.json")["study_identity"]
    training = diagnostics / "training"
    retained = out / "retained"
    retained.mkdir(exist_ok=True, mode=0o700)
    for update in report["updates"]:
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
        pending.rename(target)


def capture(command: list[str], out: Path, env: dict | None = None) -> int:
    with subprocess.Popen(command, env=env) as trainer:
        while trainer.poll() is None:
            retain_commits(out)
            try:
                trainer.wait(timeout=15)
            except subprocess.TimeoutExpired:
                continue
        retain_commits(out)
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
