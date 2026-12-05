"""Pin one archived snapshot for the gating or proposer-utility replay."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from refinement_replay import SNAPSHOTS
from stage_task24 import stage_file

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task21 import Task21Control


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=(27, 28), required=True)
    parser.add_argument("--seed", type=int, choices=SNAPSHOTS, required=True)
    parser.add_argument("--episodes", type=int, choices=(128, 384), required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--prior", required=True)
    parser.add_argument("--verify-utility", action="store_true")
    parser.add_argument("--wall", type=int, default=240)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        parser.error("Expected an immutable checkout")
    if args.task == 28 and (not args.cohort or args.cohort.name != "audited.json"):
        parser.error("Proposer utility requires the frozen independent cohort")
    if args.verify_utility and (args.task != 28 or args.episodes != 384):
        parser.error("Verifier confirmation requires a late Task 28 snapshot")
    receipt = read_json(args.receipt)
    parent = receipt["identity"]
    control = Path(f"configs/task21-main{'-2027' if args.seed == 2027 else ''}.json")
    if parent["arm"] != "B" or parent["science"] != Task21Control.read(control).science:
        raise ValueError("Replay requires the matching archived B checkpoint")
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    iteration = SNAPSHOTS[args.seed][args.episodes]
    source = f"{workspace}/runs/{parent['study']}/B-seed{args.seed}/checkpoints/{iteration:06d}"
    checkpoint_hash = subprocess.check_output(
        [*remote.ssh, "sha256sum", f"{source}/complete.json"],
        text=True,
    ).split()[0]
    identity = {
        "checkpoint_identity": parent,
        "template_identity": parent,
        "seed": args.seed,
        "exposure": args.episodes,
        "iteration": iteration,
        "checkpoint_sha256": checkpoint_hash,
        "control_sha256": file_hash(control),
        "cohort_sha256": file_hash(args.cohort) if args.task == 28 else None,
    }
    manifest = {
        "identity": identity,
        "identity_sha256": digest(identity),
        "control": str(control),
        "seed": args.seed,
        "method": "B",
    }
    cell = f"B-seed{args.seed}-{args.episodes}"
    path = Path(f"runs/task{args.task}") / cell / "manifest.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("Replay inputs differ from the existing logical cell")
    atomic_json(path, manifest)
    stage_file(remote, path, f"{workspace}/runs/repair-selfplay-2026-task{args.task}-v1/{cell}")
    stage = "gates" if args.task == 27 else "verify-utility" if args.verify_utility else "utility"
    subprocess.run(
        [
            *remote.ssh,
            "python3",
            f"{workspace}/checkouts/{args.commit}/scripts/task25_submit.py",
            "--cell",
            cell,
            "--prior",
            args.prior,
            "--stage",
            stage,
            "--wall",
            str(args.wall),
            "--task",
            str(args.task),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
