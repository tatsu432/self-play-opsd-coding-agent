"""Verify and size the six remaining portable training runs without submitting jobs."""

from __future__ import annotations

import argparse
import json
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


def plan(root: Path) -> dict:
    histories = {arm: summarize(root, 2026, arm)["learning_curve"] for arm in ARMS}
    reference_seconds = {
        arm: sum(row["seconds"] for row in curve) / 448 for arm, curve in histories.items()
    }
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
                )
            )
        if len(anchors) != 1:
            raise ValueError("B and UG do not share a seed-specific anchor")
    return dict(
        endpoint=512,
        cases=cases,
        projected_committed_gpu_hours=sum(row["projected_committed_gpu_hours"] for row in cases),
        panel_report_available=(root / "panel-2026-summary.json").exists(),
        dispatch_performed=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    print(json.dumps(plan(args.root), indent=2, allow_nan=False))
