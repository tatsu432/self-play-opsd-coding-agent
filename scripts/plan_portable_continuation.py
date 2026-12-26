"""Verify and size the six remaining portable training runs without submitting jobs."""

from __future__ import annotations

import argparse
import json
from math import ceil
from pathlib import Path

from dispatch_panel import ARMS, PROTOCOL, proof
from summarize_portable_training import summarize

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import file_hash

TRAINER = "0eab1ffc4d4f6d77cdadd148c3d27fc7d704a6c8"


def prepared_lineage(root: Path, seed: int, arm: str) -> tuple[dict, int, Path]:
    first = root / f"online-b{seed}-{arm}-first"
    manifest = read_json(first / "manifest.json")
    identity = manifest["identity"]
    if (
        manifest["seed"] != seed
        or manifest["method"] != "B"
        or digest(identity) != manifest["identity_sha256"]
        or identity["exposure"] != 64
    ):
        raise ValueError("Wrong seed-specific B anchor")
    cell = first
    episodes = 64
    if (first / "gpu-prepared").exists():
        if (seed, arm) != (2027, "B"):
            raise ValueError("A prior dispatch requires live reconciliation")
        run = first / (first / "gpu-prepared").read_text().strip()
        results = run / "results"
        status = proof(results, "status")
        state = proof(results, "diagnostics")
        frozen = proof(results, "frozen")
        if (
            not (run / "verified-and-cleaned").exists()
            or not (run / "cutoff-cleaned").exists()
            or status["exit_code"]
            or status["artifact_upload_failed"]
            or state["identity"] != digest(frozen)
            or (frozen["seed"], frozen["method"], frozen["endpoint"]) != (seed, arm, 512)
            or frozen["study_identity"]["execution"]["anchor"] != manifest["identity_sha256"]
            or state["episodes"] != 96
            or state["marker_sha256"] != state["durable_checkpoint"]["checkpoint_marker_sha256"]
        ):
            raise ValueError("Unverified seed-2027 continuation")
        episodes = state["episodes"]
        cell = root / f"online-b{seed}-{arm}-s002"
        if read_json(cell / "resume-receipt.json") != state["durable_checkpoint"]:
            raise ValueError("Prepared continuation uses a different checkpoint")
    if any((cell / path).exists() for path in ("stage-pending", "gpu-prepared")):
        raise ValueError("Prepared continuation has a prior dispatch")
    if (cell / "source-commit").read_text().strip() != TRAINER:
        raise ValueError("Historical trainer differs")
    if file_hash(cell / "transfer-payload" / "study-protocol.json") != file_hash(PROTOCOL):
        raise ValueError("Historical protocol differs")
    return manifest, episodes, cell


def projected_allocations(
    curve: list[dict], resume: int, window: float, update_margin: float
) -> int | None:
    """Replay observed update durations and batch sizes to size the allocation envelope."""
    if max(row["seconds"] for row in curve) > window:
        return None
    remaining = 512 - resume
    offset = int(resume > 64)
    first = resume == 64
    allocations = 0
    while remaining > 0:
        allocations += 1
        elapsed = 0.0
        for _ in range(1 if first else 3):
            update = curve[offset % len(curve)]
            if elapsed and (
                elapsed >= window - update_margin or elapsed + update["seconds"] > window
            ):
                break
            elapsed += update["seconds"]
            remaining -= update["batch_attempts"]
            offset += 1
            if remaining <= 0:
                break
        first = False
    return allocations


def plan(root: Path, workload_minutes: int = 510, overhead_minutes: int = 15) -> dict:
    if not 0 < overhead_minutes < workload_minutes <= 545:
        raise ValueError("Invalid timing window for the existing training worker")
    histories = {arm: summarize(root, 2026, arm)["learning_curve"] for arm in ARMS}
    reference_seconds = {
        arm: sum(row["seconds"] for row in curve) / 448 for arm, curve in histories.items()
    }
    usable_seconds = (workload_minutes - overhead_minutes) * 60
    segment_timing = {}
    for arm, curve in histories.items():
        seconds = sorted(row["seconds"] for row in curve)
        p90 = seconds[ceil(len(seconds) * 0.9) - 1]
        segment_timing[arm] = dict(
            measured_updates=len(seconds),
            p90_update_minutes=p90 / 60,
            maximum_update_minutes=seconds[-1] / 60,
            updates_at_p90=int(usable_seconds // p90),
            updates_at_observed_maximum=int(usable_seconds // seconds[-1]),
        )
    cases = []
    for seed in range(2027, 2030):
        anchors = set()
        for arm in ARMS:
            manifest, episodes, cell = prepared_lineage(root, seed, arm)
            anchors.add(manifest["identity_sha256"])
            remaining = 512 - episodes
            seconds = reference_seconds[arm] * remaining
            cases.append(
                dict(
                    seed=seed,
                    arm=arm,
                    resume_episodes=episodes,
                    remaining=remaining,
                    prepared_cell=cell.name,
                    projected_committed_gpu_hours=seconds / 3600,
                    projected_allocations=projected_allocations(
                        histories[arm],
                        episodes,
                        usable_seconds,
                        segment_timing[arm]["p90_update_minutes"] * 60,
                    ),
                )
            )
        if len(anchors) != 1:
            raise ValueError("B and UG do not share a seed-specific anchor")
    estimate = [row["projected_allocations"] for row in cases]
    prior_by_arm = {
        arm: sum(1 for _ in root.glob(f"online-b*-{arm}-*/gpu-prepared")) for arm in ARMS
    }
    limit = read_json(root / "online-capped-allocation-plan.json")["training"]["allocations_max"]
    return dict(
        endpoint=512,
        cases=cases,
        prior_gpu_allocations=sum(prior_by_arm.values()),
        prior_gpu_allocations_by_arm=prior_by_arm,
        allocation_limit=limit,
        projected_new_allocations=sum(n for n in estimate if n is not None)
        if all(n is not None for n in estimate)
        else None,
        segment_timing=segment_timing,
        workload_minutes=workload_minutes,
        setup_and_archive_allowance_minutes=overhead_minutes,
        projected_committed_gpu_hours=sum(row["projected_committed_gpu_hours"] for row in cases),
        panel_report_available=(root / "panel-2026-summary.json").exists(),
        dispatch_performed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workload-minutes", type=int, default=510)
    parser.add_argument("--overhead-minutes", type=int, default=15)
    args = parser.parse_args()
    print(
        json.dumps(
            plan(args.root, args.workload_minutes, args.overhead_minutes), indent=2, allow_nan=False
        )
    )
