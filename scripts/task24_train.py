"""Replay archived paired gradients and launch the coefficient-only A-prime arm."""

from __future__ import annotations

import argparse
import fcntl
import os
import sys
from pathlib import Path

import task21_experiment
from task19_experiment import execution_identity
from task23_experiment import checked_inputs, stopped

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task19_rollout import Repair
from selfplay_opsd.task19_train import norm
from selfplay_opsd.task21 import Task21Control, Task21Study
from selfplay_opsd.task24 import NAMESPACE, strength_coefficient

ROOT = Path("/runs") / NAMESPACE
ORIGINAL = 0.1717172194518303
INITIAL_ONLY = 0.047199669392143366


def archived_groups(source: Path, identity: dict) -> dict[str, list[tuple[Path, Path, str]]]:
    strata: dict[str, list[tuple[Path, Path, str]]] = {
        stage: [] for stage in ("early", "middle", "late")
    }
    for path in sorted((source / "iterations").glob("*.json")):
        row = read_json(path)
        if not row["batch"]:
            continue
        if row["identity"] != identity:
            raise ValueError("Gradient archive iteration differs from the frozen B run")
        checkpoint = source / "checkpoints" / f"{row['iteration'] - 1:06d}"
        if not (checkpoint / "complete.json").is_file():
            continue
        previous = read_json(source / "iterations" / f"{row['iteration'] - 1:06d}.json")
        batch = source / "batches" / row["batch"]["path"]
        if not batch.is_file():
            continue
        if file_hash(batch) != row["batch"]["sha256"]:
            raise ValueError("Archived B gradient inputs differ from the committed batch")
        content = read_json(batch)
        if content["policy"] != previous["snapshot"]:
            raise ValueError("Gradient replay requires the exact pre-update policy")
        episodes = previous["episodes"]
        stage = "early" if episodes < 128 else "middle" if episodes < 384 else "late"
        strata[stage].extend(
            (checkpoint, batch, key) for key, rows in content["repairs"].items() if len(rows) == 4
        )
    return {
        stage: sorted(rows, key=lambda row: digest([row[0].name, row[2]]))[:4]
        for stage, rows in strata.items()
    }


def calibrate(output: Path, manifest: dict) -> None:
    measured: list[dict] = []
    for source in manifest["identity"]["sources"]:
        config, worker, repository = checked_inputs(source)
        original = source["identity"]["checkpoint_identity"]
        runtime = execution_identity()
        if any(
            runtime[key] != original["execution"][key]
            for key in (
                "image",
                "worker_image",
                "packages",
                "model",
                "model_revision",
                "tokenizer_revision",
                "device",
            )
        ):
            raise ValueError("Calibration must use the archived B execution runtime")
        location = Path("/runs") / original["study"] / f"B-seed{config.seed}"
        groups = archived_groups(location, original)
        if not any(groups.values()):
            continue
        policy = SharedPolicy(config)
        study = Task21Study(config, "B", policy, worker, repository, output, runtime, mode="shared")
        for stage, candidates in groups.items():
            for checkpoint, batch, group in candidates:
                receipt = (
                    output / "pairs" / f"{config.seed}-{digest([checkpoint.name, group])}.json"
                )
                if stopped():
                    return
                if receipt.is_file():
                    measured.append(read_json(receipt))
                    continue
                state, metadata = CheckpointManager.load(checkpoint)
                content = read_json(batch)
                if metadata["identity"] != original or metadata["snapshot"] != content["policy"]:
                    raise ValueError("Replay checkpoint and behavior snapshot disagree")
                policy.restore(state["policy"])
                del state
                if policy.version() != content["policy"]:
                    raise ValueError("Restored B adapter differs from the behavior snapshot")
                repairs = [Repair.model_validate(row) for row in content["repairs"][group]]
                raw_rl, raw_ungated, _ = study.student_gradient(repairs, gated=False, use_sd=True)
                rl_norm, ungated_norm = norm(raw_rl), norm(raw_ungated)
                del raw_rl, raw_ungated
                raw_rl, raw_gated, _ = study.student_gradient(repairs, gated=True, use_sd=True)
                gated_norm = norm(raw_gated)
                del raw_rl, raw_gated
                result = {
                    "seed": config.seed,
                    "stage": stage,
                    "snapshot": metadata["snapshot"],
                    "batch_sha256": file_hash(batch),
                    "group": group,
                    "rl_norm": rl_norm,
                    "ungated_norm": ungated_norm,
                    "gated_norm": gated_norm,
                    "ratio": gated_norm / ungated_norm if ungated_norm else None,
                }
                atomic_json(receipt, result)
                measured.append(result)
        del study, policy
    valid = [pair for pair in measured if pair["ratio"] is not None]
    stages = {(row["seed"], row["stage"]) for row in valid}
    complete = stages == {
        (seed, stage) for seed in (2026, 2027) for stage in ("early", "middle", "late")
    }
    atomic_json(
        output / "calibration.json",
        {
            "identity": manifest["identity"],
            "pairs": measured,
            "basis": "paired-training-snapshots" if complete else "published-initialization-only",
            "coefficient": strength_coefficient([row["ratio"] for row in valid], ORIGINAL)
            if complete
            else INITIAL_ONLY,
        },
    )


def train(output: Path, manifest: dict) -> None:
    identity = manifest["identity"]
    record = ROOT / "calibration" / "calibration.json"
    control_file = Path("/workspace") / manifest["control"]
    if (
        file_hash(record) != identity["calibration_sha256"]
        or file_hash(control_file) != identity["control_sha256"]
    ):
        raise ValueError("Frozen calibration or historical training control differs")
    base = Task21Control.read(control_file)
    if base.science != identity["checkpoint_identity"]["science"]:
        raise ValueError("A-prime must use the matching historical A control")
    if output.name != f"A-seed{base.seed}" or base.endpoint != 512:
        raise ValueError("Training output or exposure differs from the planned A-prime cell")
    frozen = output / "control.json"
    control = Task21Control.model_validate(
        base.model_dump()
        | {
            "study": NAMESPACE,
            "calibrated_ungated_scale": read_json(record)["coefficient"],
        }
    ).model_dump(mode="json")
    if frozen.is_file() and read_json(frozen) != control:
        raise ValueError("A-prime control changed across training attempts")
    atomic_json(frozen, control)
    os.environ.update(SELFPLAY_WANDB_METHOD="Aprime", SELFPLAY_WANDB_JOB_TYPE="training")
    sys.argv = [
        "task21_experiment.py",
        "--operation",
        "main",
        "--arm",
        "A",
        "--settings",
        str(frozen),
        "--output",
        str(output),
        "--expected-initial",
        identity["checkpoint_identity"]["initial"],
    ]
    task21_experiment.main()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true")
    mode.add_argument("--train", action="store_true")
    args = parser.parse_args()
    if (
        args.output.parent != ROOT
        or os.getenv("SLURM_JOB_ACCOUNT") != "cpsc4880"
        or not os.getenv("SLURM_JOB_ID")
        or not os.getenv("SELFPLAY_WORKER_TOKEN")
        or os.getenv("SELFPLAY_ALLOCATED_GPU_COUNT") != "1"
    ):
        raise RuntimeError("Task 24 training requires the guarded H200 worker and allocation")
    os.umask(0o077)
    manifest = read_json(args.output / "manifest.json")
    if digest(manifest["identity"]) != manifest["identity_sha256"]:
        raise ValueError("Task 24 manifest checksum differs")
    with (args.output / ".task24.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.calibrate:
            if not (args.output / "calibration.json").is_file():
                calibrate(args.output, manifest)
        else:
            train(args.output, manifest)


if __name__ == "__main__":
    main()
