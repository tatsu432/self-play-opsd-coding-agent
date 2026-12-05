"""Restore verified historical PDB snapshots and their on-policy candidate records."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

from task19_experiment import execution_identity
from task23_experiment import check_canary, checked_inputs

from selfplay_opsd.core import read_json
from selfplay_opsd.storage import CheckpointManager, file_hash, restore_rng
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task19_rollout import Repair
from selfplay_opsd.task21 import Task21Study
from selfplay_opsd.task25 import RUNTIME_KEYS

SNAPSHOTS = {2026: {128: 6, 384: 15}, 2027: {128: 6, 384: 16}}


def load_snapshot(manifest: dict, output: Path) -> tuple[Task21Study, dict, dict, Path]:
    identity = manifest["identity"]
    cfg, worker, repository = checked_inputs(manifest)
    runtime = execution_identity()
    expected = identity["checkpoint_identity"]
    if any(runtime[key] != expected["execution"][key] for key in RUNTIME_KEYS):
        raise ValueError("Replay must use the exact historical runtime")
    check_canary(worker, repository)
    historical = Path("/runs") / expected["study"] / f"B-seed{cfg.seed}"
    location = historical / "checkpoints" / f"{identity['iteration']:06d}"
    if file_hash(location / "complete.json") != identity["checkpoint_sha256"]:
        raise ValueError("Snapshot checksum differs from the frozen manifest")
    state, record = CheckpointManager.load(location)
    if record["identity"] != expected or record["episodes"] != identity["exposure"]:
        raise ValueError("Replay checkpoint belongs to a different run or exposure")
    policy = SharedPolicy(cfg)
    study = Task21Study(
        cfg, "B", policy, worker, repository, output / "diagnostic", runtime, mode="shared"
    )
    restore_snapshot(study, state, record)
    return study, state, record, historical


def restore_snapshot(study: Task21Study, state: dict, record: dict) -> None:
    study.policy.restore(deepcopy(state["policy"]))
    restore_rng(state["rng"])
    study.snapshot = study.policy.version()
    if study.snapshot != record["snapshot"]:
        raise ValueError("Failed to restore the exact archived shared adapter")
    study.iteration, study.episodes = record["iteration"], record["episodes"]
    study.tokens, study.proposal_groups = state["tokens"], state["proposal_groups"]
    study.seen = set(state["seen"])


def checked_repairs(rows: list[dict], task: str) -> list[Repair]:
    repairs = [Repair.model_validate(row) for row in rows]
    if (
        len(repairs) != 4
        or len({row.seed for row in repairs}) != 4
        or any(
            row.task_id != task
            or any(
                len(turn.ids) != len(turn.logps)
                or (
                    turn.ids
                    and (
                        not turn.teacher_prompt
                        or len(turn.teacher_logps or []) != len(turn.ids)
                        or len(turn.frozen_student_logps or []) != len(turn.ids)
                    )
                )
                for turn in row.turns
            )
            for row in repairs
        )
    ):
        raise ValueError("Archive does not contain four matching behavior and teacher traces")
    return repairs


def archived_candidates(historical: Path, record: dict) -> list[dict]:
    successor = historical / "iterations" / f"{record['iteration'] + 1:06d}.json"
    if not successor.is_file():
        return []
    next_record = read_json(successor)
    info = next_record["batch"]
    path = historical / "batches" / info["path"]
    if next_record["identity"] != record["identity"] or file_hash(path) != info["sha256"]:
        raise ValueError("Next-batch archive does not match the checkpoint lineage")
    batch = read_json(path)
    if batch["policy"] != record["snapshot"]:
        raise ValueError("Archived behavior belongs to a different policy snapshot")
    families = {
        item["task"]: item["family"]
        for group in batch["proposals"]
        for item in group
        if item["task"]
    }
    rows = []
    for task, repairs in batch["repairs"].items():
        checked_repairs(repairs, task)
        rows.append(
            {"task": task, "family": families[task], "origin": "archive", "repairs": repairs}
        )
    return rows
