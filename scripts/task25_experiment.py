"""Run a frozen seed-replication cell on the accepted Yale worker."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from functools import cached_property
from pathlib import Path

from task21_experiment import run_study

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task21 import Task21Study
from selfplay_opsd.task22 import Reference, Task22Study
from selfplay_opsd.task22_contract import MATCHED_DATA, REPLICATION
from selfplay_opsd.task25 import (
    A_PRIME,
    CALIBRATION_SHA256,
    NAMESPACE,
    REFERENCE_TOKENS,
    RUNTIME_KEYS,
    arm_for,
    control_for,
)

TASK24 = Path("/runs/repair-selfplay-2026-task24-v1")
ROOT = Path("/runs") / NAMESPACE


class ReplicationAlignmentStudy(Task22Study):
    @property
    def identity(self) -> dict:
        return Task21Study.identity.fget(self) | {"reference": self.cfg.reference_sha256}

    def evaluate(self, split: str, should_stop=lambda: False) -> dict:
        # The historical reuse path only knows the original two seed identities.
        return Task21Study.evaluate(self, split, should_stop)

    @cached_property
    def reference_cache(self) -> list[Reference]:
        directory = self.output.parent.parent / REPLICATION / "align-qualify-seed2026"
        gate = directory / "complete-align-qualify.json"
        cache = directory / "references.json"
        result = read_json(gate)["result"]
        records = read_json(cache)
        rows = [
            [row[key] for key in ("task_id", "prompt", "targets", "mask")]
            for row in records["rows"]
        ]
        checksum = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
        if (
            file_hash(gate) != self.cfg.alignment_gate_hash
            or not result["ready"]
            or file_hash(cache) != result["tokenized_sha256"]
            or records["data"] != self.repository.hash
            or records["reference"] != self.cfg.reference_sha256
            or records["worker"] != self.sandbox.identity()
            or checksum != REFERENCE_TOKENS
            or any(records["execution"][key] != self.execution[key] for key in RUNTIME_KEYS)
        ):
            raise ValueError("Archived alignment reference differs from the frozen replication")
        return self.tokenized(records)


def check_replication_start(study: Task21Study) -> None:
    manifest = read_json(study.output / "manifest.json")
    template = manifest["identity"]["template_identity"]
    if (
        study.repository.hash != MATCHED_DATA
        or template["data"] != study.repository.hash
        or template["worker"] != study.sandbox.identity()
        or any(template["execution"][key] != study.execution[key] for key in RUNTIME_KEYS)
    ):
        raise ValueError(
            "Replication runtime or training data differs from the historical template"
        )
    initial = study.output.parent / f"initial-seed{study.cfg.seed}.json"
    record = {
        "seed": study.cfg.seed,
        "initial": study.initial,
        "data": study.repository.hash,
        "runtime": {key: study.execution[key] for key in RUNTIME_KEYS},
    }
    with initial.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if initial.is_file():
            if read_json(initial) != record:
                raise ValueError("Within-seed adapter initialization or runtime differs")
        else:
            atomic_json(initial, record)


def train(output: Path) -> None:
    manifest = read_json(output / "manifest.json")
    identity = manifest["identity"]
    if digest(identity) != manifest["identity_sha256"] or identity["stage"] != "train":
        raise ValueError("Training manifest identity differs")
    method, seed = identity["method"], identity["seed"]
    if output.name != f"{method}-seed{seed}":
        raise ValueError("Training cell name differs from its frozen identity")
    alignment = method in {"C", "D"}
    name = "task22-seed2027-main.json" if alignment else "task21-main-2027.json"
    template = Path("/workspace/configs") / name
    if file_hash(template) != identity["control_sha256"]:
        raise ValueError("Historical recipe differs from the frozen manifest")
    cfg = control_for(method, seed, read_json(template))
    if cfg.science != identity["science"]:
        raise ValueError("Replication control differs from the frozen manifest")
    if method == "Aprime":
        calibration = TASK24 / "calibration/calibration.json"
        if (
            file_hash(calibration) != identity["calibration_sha256"]
            or identity["calibration_sha256"] != CALIBRATION_SHA256
            or read_json(calibration)["coefficient"] != A_PRIME
        ):
            raise ValueError("A-prime calibration differs from the Task 24 receipt")
    control = output / "control.json"
    payload = cfg.model_dump(mode="json")
    if control.is_file() and read_json(control) != payload:
        raise ValueError("Control changed between allocation attempts")
    atomic_json(control, payload)
    os.environ.update(SELFPLAY_WANDB_METHOD=method, SELFPLAY_WANDB_JOB_TYPE="training")
    args = argparse.Namespace(
        operation="main",
        arm=arm_for(method),
        output=output,
        expected_initial=None,
        resume=None,
        checkpoint_iteration=None,
        evaluation_exposure=512,
    )
    run_study(args, cfg, ReplicationAlignmentStudy if alignment else Task21Study)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", required=True, choices=("train", "eval", "offline"))
    args = parser.parse_args()
    if args.output.parent != ROOT:
        raise ValueError("Expected the guarded Task 25 output directory")
    os.umask(0o077)
    with (args.output / ".task25.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "train":
            train(args.output)
        else:
            from task25_evaluate import evaluate

            evaluate(args.output, offline=args.stage == "offline")


if __name__ == "__main__":
    main()
