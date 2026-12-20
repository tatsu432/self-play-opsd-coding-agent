"""Run a bounded segment of the matched 512-episode portable training study."""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import time
from pathlib import Path

from refinement_replay import restore_snapshot
from replay_batch import runtime_receipt, verified_snapshot
from task19_experiment import execution_identity
from task23_experiment import check_canary

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.portable_study import MatchedUngatedStudy
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task21 import PdbRepository, Task21Study

STUDY = "repair-selfplay-2026-task21-portable-matched-v1"
ANCHOR = 64
ENDPOINT = 512


def advance_segment(study, updates, should_stop, publish):
    for _ in range(updates):
        if study.episodes == ENDPOINT or should_stop():
            return
        if study.empty_batches >= 4:
            raise RuntimeError("Four proposal refills produced no verified training tasks")
        following = min(value for value in study.cfg.milestones() if value > study.episodes)
        maximum_tasks = (following - study.episodes) // study.student_group_size
        if maximum_tasks < 1:
            raise ValueError("Training exposure cannot reach the next milestone in whole groups")
        publish(study.update(maximum_tasks, []))
        print(f"Committed update {study.iteration} at {study.episodes} episodes", flush=True)


def run(args: argparse.Namespace) -> None:
    if file_hash(args.protocol) != args.protocol_sha256:
        raise ValueError("The matched online protocol must be pinned")
    protocol = read_json(args.protocol)
    if (protocol["study"], protocol["anchor_exposure"], protocol["endpoint"]) != (
        STUDY,
        ANCHOR,
        ENDPOINT,
    ):
        raise ValueError("Unexpected protocol or exposure")
    manifest = read_json(args.manifest)
    cfg, state, historical, _ = verified_snapshot(args.root, manifest)
    if (
        manifest["method"] != "B"
        or historical["episodes"] != ANCHOR
        or cfg.endpoint != ENDPOINT
        or cfg.seed not in protocol["training_seeds"]
        or args.objective not in protocol["objectives"]
    ):
        raise ValueError("Selected arm and seed require the frozen B checkpoint and endpoint")
    runtime = execution_identity()
    if runtime["device"] != "NVIDIA L40S":
        raise ValueError("The online study requires the qualified L40S path")
    portability = runtime_receipt(args, historical["identity"]["execution"], runtime)
    worker = SandboxBackend(
        cfg.sandbox.model_copy(update={"remote_url": os.environ["SELFPLAY_WORKER_URL"]})
    )
    worker.preflight()
    repository = PdbRepository(args.data)
    if (worker.identity(), repository.hash) != (
        historical["identity"]["worker"],
        historical["identity"]["data"],
    ):
        raise ValueError("Worker or training data differs from the anchor")
    check_canary(worker, repository)

    # The historical control was validated on load. Only its study label is replaced.
    cfg = cfg.model_copy(update={"study": STUDY})
    source = Path(__file__).resolve().parents[1]
    execution = runtime | {
        "portable_execution": portability,
        "online_protocol_sha256": args.protocol_sha256,
        "controller_sha256": file_hash(Path(__file__)),
        "trainer_sha256": file_hash(source / "src/selfplay_opsd/task21.py"),
        "matched_auxiliary_sha256": file_hash(source / "src/selfplay_opsd/portable_study.py"),
        "anchor": manifest["identity_sha256"],
        "objective": args.objective,
    }
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    cls = MatchedUngatedStudy if args.objective == "UG" else Task21Study
    study = cls(
        cfg,
        "B",
        SharedPolicy(cfg),
        worker,
        repository,
        args.output / "training",
        execution,
        mode="shared",
    )
    study.initial = historical["snapshot"]
    frozen = {
        "study_identity": study.identity,
        "seed": cfg.seed,
        "method": args.objective,
        "anchor_exposure": ANCHOR,
        "endpoint": ENDPOINT,
    }
    atomic_json(args.output / "frozen.json", frozen)
    if args.resume:
        if file_hash(args.resume / "complete.json") != args.resume_sha256:
            raise ValueError("The segment checkpoint is not pinned")
        previous = CheckpointManager.verify(args.resume)
        if previous["identity"] != study.identity or not ANCHOR <= previous["episodes"] < ENDPOINT:
            raise ValueError("Cannot continue a different or completed study")
        batch = previous["batch"]
        name = f"{previous['iteration']:06d}.json"
        batch_path = args.resume / name
        if batch["path"] != name or file_hash(batch_path) != batch["sha256"]:
            raise ValueError("Committed trajectory changed during restore")
        target = study.output / "batches" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(batch_path, target)
        study.restore(args.resume)
    else:
        restore_snapshot(study, state, historical)
        study.empty_batches = state["empty_batches"]
        study.protected = {study.iteration}
    start = study.iteration
    records: list[dict] = []
    stopped = False

    def request_stop(*_):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGUSR1, request_stop)
    cutoff = time.monotonic() + args.segment_seconds

    def publish(metrics: dict) -> None:
        assert study.latest is not None
        records.append(metrics)
        atomic_json(
            args.output / "diagnostics.json",
            {
                "identity": digest(frozen),
                "start_iteration": start,
                "iteration": study.iteration,
                "episodes": study.episodes,
                "complete": study.episodes == ENDPOINT,
                "snapshot": study.snapshot,
                "marker_sha256": file_hash(study.latest / "complete.json"),
                "updates": records,
            },
        )

    advance_segment(study, args.updates, lambda: stopped or time.monotonic() >= cutoff, publish)
    if not records:
        raise RuntimeError("The segment produced no new committed checkpoint")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "data", "device-evidence", "protocol", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("device-evidence-sha256", "protocol-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--objective", choices=("B", "UG"), required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--segment-seconds", type=int, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--resume-sha256")
    args = parser.parse_args()
    if args.updates < 1 or args.segment_seconds < 1:
        parser.error("Segments need positive update and time bounds")
    if bool(args.resume) != bool(args.resume_sha256):
        parser.error("A resumed checkpoint requires its complete.json SHA-256")
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
