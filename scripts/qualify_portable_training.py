"""Qualify one portable on-policy update and replay its checkpoint continuation."""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from refinement_replay import restore_snapshot
from replay_batch import runtime_receipt, verified_snapshot
from task19_experiment import execution_identity
from task23_experiment import check_canary

from selfplay_opsd.accelerated import BufferedPolicy, compiler_arithmetic_environment
from selfplay_opsd.core import digest, read_json
from selfplay_opsd.portable_study import MatchedUngatedStudy, SharedGradientStudy
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task21 import PdbRepository, Task21Control, Task21Study

STUDY = "repair-selfplay-2026-task21-portable-resume-qualification-v1"


def state_digest(value) -> str:
    """Compare optimizer moments, RNG streams and cursor content independent of file layout."""
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        return digest([str(value.dtype), value.shape, hashlib.sha256(value.tobytes()).hexdigest()])
    if isinstance(value, dict):
        return digest(sorted((str(k), state_digest(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple)):
        return digest([state_digest(v) for v in value])
    if isinstance(value, set):
        return digest(sorted(value))
    return digest(value)


def recovery_state(checkpoint: Path) -> str:
    state, _ = CheckpointManager.load(checkpoint)
    return state_digest(
        {
            key: state[key]
            for key in ("tokens", "seen", "rng", "proposal_groups", "empty_batches", "protected")
        }
        | {"optimizer": state["policy"]["optimizer"]}
    )


def update(study: Task21Study) -> dict:
    before = study.episodes
    metrics = study.update(1, [])
    if (
        study.latest is None
        or study.episodes - before != 4
        or not metrics["shared"]["optimizer_step"]
    ):
        raise ValueError("Qualification requires one complete group and a nonzero optimizer step")
    record = CheckpointManager.verify(study.latest)
    batch = study.output / "batches" / record["batch"]["path"]
    if file_hash(batch) != record["batch"]["sha256"]:
        raise ValueError("Training batch hash changed after commit")
    return {
        "iteration": record["iteration"],
        "episodes": record["episodes"],
        "snapshot": record["snapshot"],
        "joint": metrics["shared"],
        "checkpoint_sha256": file_hash(study.latest / "complete.json"),
        "batch_sha256": file_hash(batch),
        "training_seconds": metrics["timing"]["total"],
        "dynamic_norm_match": {
            key: value
            for key, value in metrics.get("dynamic_norm_match", {}).items()
            if key != "backward_seconds"
        },
    }


def semantic_batch(path: Path) -> str:
    """Preserve sample, reward, behavior scores and tool outcomes in the replay check."""
    batch = read_json(path)
    for trajectories in batch["repairs"].values():
        for episode in trajectories:
            episode.pop("timings", None)
    return digest(batch)


def configure_study(cls, cfg, policy, worker, repository, output, execution, state, record):
    study = cls(cfg, "B", policy, worker, repository, output, execution, mode="shared")
    restore_snapshot(study, state, record)
    study.initial = study.snapshot
    study.protected = {study.iteration}
    study.empty_batches = state["empty_batches"]
    return study


def run(args) -> None:
    manifest = read_json(args.manifest)
    cfg, state, record, _ = verified_snapshot(args.root, manifest)
    if manifest["method"] != "B" or record["episodes"] not in (64, 128):
        raise ValueError("Qualify from a verified early B shared-adapter checkpoint")
    identity = execution_identity()
    if identity["device"] != "NVIDIA L40S":
        raise ValueError("The portable qualification requires the qualified L40S device")
    portability = runtime_receipt(args, record["identity"]["execution"], identity)
    worker = SandboxBackend(
        cfg.sandbox.model_copy(update={"remote_url": os.environ["SELFPLAY_WORKER_URL"]})
    )
    worker.preflight()
    repository = PdbRepository(args.data)
    if (record["identity"]["worker"], record["identity"]["data"]) != (
        worker.identity(),
        repository.hash,
    ):
        raise ValueError("Checkpoint worker or task data changed")
    check_canary(worker, repository)
    cfg = Task21Control.model_validate(cfg.model_dump(mode="json") | {"study": STUDY})
    source_hash = file_hash(Path(__file__))
    baseline_class = MatchedUngatedStudy if args.objective == "UG" else Task21Study
    decoder = args.decoder or ("buffered" if args.candidate else "historical")
    gradient = args.gradient or (
        "shared" if args.candidate and args.objective == "UG" else "historical"
    )
    if gradient != "historical" and args.objective != "UG":
        raise ValueError("Only UG uses gradient norm matching")
    study_class = SharedGradientStudy if gradient != "historical" else baseline_class
    execution = identity | {
        "portable_training_qualification_sha256": source_hash,
        "decoder": decoder,
        "gradient": gradient,
        "decoder_sha256": file_hash(
            Path(__file__).resolve().parents[1] / "src/selfplay_opsd/accelerated.py"
        ),
        "anchor": manifest["identity_sha256"],
        "portable_execution": portability,
        "student_objective": args.objective,
        "norm_matching_sha256": file_hash(
            Path(__file__).resolve().parents[1] / "src/selfplay_opsd/portable_study.py"
        ),
    }
    if decoder == "compile":
        execution["compiler_arithmetic"] = compiler_arithmetic_environment()
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    frozen = {
        "purpose": "portable-on-policy-training-resume-qualification",
        "execution": execution,
        "config": cfg.science,
        "anchor_snapshot": record["snapshot"],
        "anchor_exposure": record["episodes"],
        "worker": worker.identity(),
        "data": repository.hash,
    }
    atomic_json(args.output / "frozen.json", frozen)
    if decoder == "historical":
        policy = SharedPolicy(cfg)
    else:
        policy = BufferedPolicy(cfg)
        if decoder == "compile":
            policy.compile_decode()
    historical = None
    historical_batch = None
    historical_state = None
    if args.compare_historical:
        if decoder != "historical":
            policy.generate = SharedPolicy.generate.__get__(policy)
        reference_execution = execution | {"decoder": "historical", "gradient": "historical"}
        reference_execution.pop("compiler_arithmetic", None)
        reference = configure_study(
            baseline_class,
            cfg,
            policy,
            worker,
            repository,
            args.output / "historical",
            reference_execution,
            state,
            record,
        )
        historical = update(reference)
        assert reference.latest is not None
        historical_batch = semantic_batch(
            reference.output
            / "batches"
            / CheckpointManager.verify(reference.latest)["batch"]["path"]
        )
        historical_state = recovery_state(reference.latest)
        del reference
        if decoder != "historical":
            del policy.generate
    direct = configure_study(
        study_class,
        cfg,
        policy,
        worker,
        repository,
        args.output / "direct",
        execution,
        state,
        record,
    )
    direct.recompute_auxiliary = gradient == "recompute"
    first = update(direct)
    assert direct.latest is not None
    checkpoint = direct.latest
    first_meta = CheckpointManager.verify(checkpoint)
    compatible = None
    if historical is not None:
        compatible = (
            historical["snapshot"] == first["snapshot"]
            and historical["joint"] == first["joint"]
            and historical["dynamic_norm_match"] == first["dynamic_norm_match"]
            and historical_state == recovery_state(checkpoint)
            and historical_batch
            == semantic_batch(direct.output / "batches" / first_meta["batch"]["path"])
        )
    baseline = update(direct)
    assert direct.latest is not None
    baseline_meta = CheckpointManager.verify(direct.latest)

    resumed = study_class(
        cfg, "B", policy, worker, repository, args.output / "resumed", execution, mode="shared"
    )
    resumed.recompute_auxiliary = gradient == "recompute"
    resumed.initial = frozen["anchor_snapshot"]
    first_name = first_meta["batch"]["path"]
    (resumed.output / "batches").mkdir()
    copied = resumed.output / "batches" / first_name
    shutil.copyfile(direct.output / "batches" / first_name, copied)
    resumed.restore(checkpoint)
    replayed = update(resumed)
    assert resumed.latest is not None
    replay_meta = CheckpointManager.verify(resumed.latest)
    exact_batch = semantic_batch(
        direct.output / "batches" / baseline_meta["batch"]["path"]
    ) == semantic_batch(resumed.output / "batches" / replay_meta["batch"]["path"])
    exact_adapter = baseline["snapshot"] == replayed["snapshot"]
    exact_joint = (
        baseline["joint"] == replayed["joint"]
        and baseline["dynamic_norm_match"] == replayed["dynamic_norm_match"]
    )
    exact_state = recovery_state(direct.latest) == recovery_state(resumed.latest)
    passed = exact_batch and exact_adapter and exact_joint and exact_state
    atomic_json(
        args.output / "diagnostics.json",
        {
            "identity": digest(frozen),
            "ready": passed and compatible is not False,
            "historical": historical,
            "historical_first_update_matches": compatible,
            "first_update": first,
            "uninterrupted": baseline,
            "resumed": replayed,
            "same_semantic_batch": exact_batch,
            "same_adapter": exact_adapter,
            "same_joint_metrics": exact_joint,
            "same_recovery_state": exact_state,
        },
    )
    if not passed:
        raise ValueError(
            "Portable checkpoint continuation did not reproduce the same policy update"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "manifest", "data", "output", "device-evidence"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--device-evidence-sha256", required=True)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--decoder", choices=("historical", "buffered", "compile"))
    parser.add_argument("--gradient", choices=("historical", "shared", "recompute"))
    parser.add_argument("--compare-historical", action="store_true")
    parser.add_argument("--objective", choices=("B", "UG"), default="B")
    args = parser.parse_args()
    os.umask(0o077)
    run(args)


if __name__ == "__main__":
    main()
