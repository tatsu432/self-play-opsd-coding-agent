"""Separate one-batch GPU compatibility diagnostic. Never submit or resume a course job."""

from __future__ import annotations

import argparse
import math
import os
import time
from pathlib import Path
from statistics import median

import torch
from refinement_replay import restore_snapshot
from replay_batch import complete_groups, verified_inputs
from task19_experiment import execution_identity
from task23_experiment import check_canary
from task28_experiment import zero_adam

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.mechanism import NOMINAL, PROPOSER, plus
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash, restore_rng, rng_state
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task19_train import add_gradient, joint_step
from selfplay_opsd.task21 import PdbRepository, Task21Study
from selfplay_opsd.task25 import RUNTIME_KEYS

B128 = "786989ffd193a379341462e05361ecf8e7405f8e30dab2446fdf898092b549bd"


DEVICE_NAMES = {
    "h100": {"NVIDIA H100 80GB HBM3", "NVIDIA H100 PCIe", "NVIDIA H100"},
    "l40s": {"NVIDIA L40S"},
    "rtx-pro-6000": {
        "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "NVIDIA RTX PRO 6000 Blackwell Server Edition (96GB)",
    },
}


def check_device(original, observed, device="h100"):
    if original["device"] != "NVIDIA H200" or observed["device"] not in DEVICE_NAMES[device]:
        raise ValueError(f"Expected recorded H200 source and {device.upper()} target")
    for key in RUNTIME_KEYS:
        if key != "device" and original[key] != observed[key]:
            raise ValueError(f"Additional execution change: {key}")


def compare(repeats, archived):
    if len(repeats) != 3 or not all(math.isfinite(v) for v in [*repeats, archived]):
        raise ValueError("Need three finite observations and a finite target")
    spread = max(repeats) - min(repeats)
    error = abs(median(repeats) - archived)
    return dict(
        repeats=repeats,
        archived=archived,
        repeat_range=spread,
        absolute_error=error,
        within_repeat_range=error <= spread,
    )


def roundtrip(policy, root, identity):
    """Verify that the next momentum step survives a private save/reload boundary."""
    version = policy.version()
    manager = CheckpointManager(root)
    checkpoint = manager.save(
        1,
        {"policy": policy.state(), "rng": rng_state(), "completed_batches": 1},
        {"diagnostic": identity, "snapshot": version},
    )
    marker = file_hash(checkpoint / "complete.json")

    def advance():
        noise = torch.rand(8, device=policy.parameters[0].device).tolist()
        score = zero_adam(argparse.Namespace(policy=policy))
        return noise, score, policy.version()

    direct = advance()
    saved, metadata = manager.load(checkpoint)
    if (
        metadata != {"diagnostic": identity, "snapshot": version}
        or saved["completed_batches"] != 1
        or file_hash(checkpoint / "complete.json") != marker
    ):
        raise ValueError("Diagnostic checkpoint identity changed")
    policy.restore(saved["policy"])
    restore_rng(saved["rng"])
    if policy.version() != version or advance() != direct:
        raise ValueError("Diagnostic resume differs from uninterrupted control")
    return {"marker_sha256": marker, "next_zero_step": direct[1], "next_snapshot": direct[2]}


def historical_step(study, batch):
    groups, rolls = complete_groups(batch)
    rl, sd = study.zeros(), study.zeros()
    support_exits = 0
    for repairs in rolls:
        task_rl, task_sd, signals = study.student_gradient(repairs, gated=True, use_sd=True)
        add_gradient(rl, task_rl, 1 / len(rolls))
        add_gradient(sd, task_sd, 1 / len(rolls))
        support_exits += signals["ratio"].count(0.0)
    proposer, _ = study.proposer_gradient(groups)
    metrics = joint_step(
        study.policy, plus(rl, sd, NOMINAL), proposer, PROPOSER, study.cfg.grad_clip
    )
    return metrics | {"support_exits": support_exits}


def run(args):
    manifest = read_json(args.manifest)
    if manifest["identity_sha256"] != B128 or manifest["method"] != "B":
        raise ValueError("Device pilot is restricted to the frozen 2026 B snapshot at 128")
    cfg, state, record, after, batch = verified_inputs(args.root, manifest)
    if digest(after) != "6f69a78acc313ac83aac8e5153d9e1655f85748be7cf86c123b7bc75bb2c3441":
        raise ValueError("Wrong B successor record")
    runtime = execution_identity()
    package = Path(__file__).resolve().parents[1] / "src/selfplay_opsd"
    training = [Path(__file__).with_name("task21_experiment.py")] + [
        package / name
        for name in (
            "task21.py",
            "task20.py",
            "pdb_proposer.py",
            "pdb_verifier.py",
            "pdb_data.py",
            "environment.py",
            "sandbox.py",
        )
    ]
    runtime["task21_code"] = digest({p.name: file_hash(p) for p in training})
    check_device(record["identity"]["execution"], runtime, args.device)
    if args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Keep diagnostic outputs outside the recovery tree")
    args.output.mkdir(parents=True, exist_ok=False)
    sandbox = SandboxBackend(
        cfg.sandbox.model_copy(update={"remote_url": os.environ["SELFPLAY_WORKER_URL"]})
    )
    attestation = sandbox.preflight()
    data = PdbRepository(args.data)
    if (
        data.hash != record["identity"]["data"]
        or sandbox.identity() != record["identity"]["worker"]
    ):
        raise ValueError("Worker or dataset identity changed")
    check_canary(sandbox, data)
    frozen = {
        "purpose": "device-compatibility-only",
        "target": args.device,
        "cuda": torch.version.cuda,
        "compute_capability": torch.cuda.get_device_capability(0),
        "manifest": B128,
        "batch": after["batch"],
        "execution": runtime,
        "original_execution": record["identity"]["execution"],
        "mechanism": file_hash(package / "mechanism.py"),
        "source": {
            name: file_hash(Path(__file__).with_name(name))
            for name in ("device_pilot.py", "replay_batch.py", "refinement_replay.py")
        },
    }
    identity = digest(frozen)
    atomic_json(
        args.output / "frozen.json",
        {"identity": identity, "inputs": frozen, "isolation": attestation},
    )
    policy = SharedPolicy(cfg)
    study = Task21Study(cfg, "B", policy, sandbox, data, args.output, runtime, mode="shared")
    observations = []
    for i in range(3):
        restore_snapshot(study, state, record)
        started = time.monotonic()
        metrics = historical_step(study, batch)
        snapshot = policy.version()
        observations.append(metrics)
        atomic_json(
            args.output / f"repeat-{i}.json",
            {
                "identity": identity,
                "snapshot": snapshot,
                "matches_archived": snapshot == after["snapshot"],
                "metrics": metrics,
                "elapsed_seconds": time.monotonic() - started,
                "peak_bytes": torch.cuda.max_memory_allocated(),
            },
        )
    target = after["metrics"]["shared"] | {"support_exits": after["metrics"]["rl"]["support_exits"]}
    comparisons = {
        k: compare([r[k] for r in observations], v) for k, v in target.items() if v is not None
    }
    boundary = roundtrip(policy, args.output, identity)
    atomic_json(
        args.output / "diagnostic.json",
        {"identity": identity, "comparisons": comparisons, "roundtrip": boundary},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "manifest", "data", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--device", choices=DEVICE_NAMES, default="h100")
    run(parser.parse_args())
