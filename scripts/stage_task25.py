"""Freeze and optionally stage one preregistered Task 25 training cell."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from stage_task24 import stage_file

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task25 import CALIBRATION_SHA256, MATRIX, NAMESPACE, arm_for, control_for


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True)
    parser.add_argument("--seed", type=int, choices=MATRIX, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--commit")
    parser.add_argument("--prior")
    parser.add_argument("--wall", type=int, default=1440)
    args = parser.parse_args()
    name = "task22-seed2027-main.json" if args.method in {"C", "D"} else "task21-main-2027.json"
    template = Path("configs") / name
    cfg = control_for(args.method, args.seed, read_json(template))
    receipt = read_json(args.receipt)
    historical = receipt["identity"]
    if historical["arm"] != arm_for(args.method) or receipt["episodes"] != 512:
        raise ValueError("Provide a verified completed historical template for the same arm")
    identity = {
        "stage": "train",
        "method": args.method,
        "seed": args.seed,
        "control_sha256": file_hash(template),
        "science": cfg.science,
        "calibration_sha256": CALIBRATION_SHA256 if args.method == "Aprime" else None,
        "template_identity": historical,
        "checkpoint_identity": historical,
    }
    manifest = {"identity": identity, "identity_sha256": digest(identity), "seed": args.seed}
    cell = f"{args.method}-seed{args.seed}"
    path = Path("runs/task25") / cell / "manifest.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("The staged cell already has a different identity")
    atomic_json(path, manifest)
    if args.commit is None:
        print(path)
        return
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit) or not args.prior:
        parser.error("Remote staging requires the immutable checkout and historical controller ID")
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    stage_file(remote, path, f"{workspace}/runs/{NAMESPACE}/{cell}")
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
            "train",
            "--wall",
            str(args.wall),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
