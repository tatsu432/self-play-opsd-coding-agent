"""Freeze the inputs to archived-gradient calibration or one A-prime training cell."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from stage_task24 import stage_file

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task21 import Task21Control
from selfplay_opsd.task24 import NAMESPACE


def original(receipt: Path, method: str, seed: int) -> dict:
    identity = read_json(receipt)["identity"]
    control = Path(f"configs/task21-main{'-2027' if seed == 2027 else ''}.json")
    config = Task21Control.read(control)
    if identity["arm"] != method or identity["science"] != config.science:
        raise ValueError("Source must be the matching historical PDB arm")
    identity = {"checkpoint_identity": identity, "control_sha256": file_hash(control)}
    return {
        "identity": identity,
        "identity_sha256": digest(identity),
        "method": method,
        "seed": seed,
        "control": str(control),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("calibrate", "train"), required=True)
    parser.add_argument("--seed", type=int, choices=(2026, 2027), default=2026)
    parser.add_argument("--task21", type=Path, default=Path("runs/task21"))
    parser.add_argument(
        "--calibration",
        type=Path,
        default=Path("runs/task24/evaluations/calibration/calibration.json"),
    )
    parser.add_argument("--commit")
    parser.add_argument("--prior")
    parser.add_argument("--wall", type=int)
    args = parser.parse_args()
    method = "B" if args.stage == "calibrate" else "A"
    seed = 2026 if args.stage == "calibrate" else args.seed
    template = original(args.task21 / f"final-{seed}-{method}-endpoint-verified.json", method, seed)
    identity = template["identity"] | {"stage": args.stage}
    if args.stage == "calibrate":
        cell = "calibration"
        identity["sources"] = [
            template,
            original(args.task21 / "final-2027-B-endpoint-verified.json", "B", 2027),
        ]
    else:
        cell = f"A-seed{seed}"
        identity["calibration_sha256"] = file_hash(args.calibration)
    manifest = template | {"identity": identity, "identity_sha256": digest(identity)}
    path = Path("runs/task24/evaluations") / cell / "manifest.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("An existing Task 24 training manifest differs")
    atomic_json(path, manifest)
    print(path)
    if not args.commit:
        return
    if (
        not re.fullmatch(r"[a-f0-9]{40}", args.commit)
        or not re.fullmatch(r"[a-f0-9]{20,32}", args.prior or "")
        or not args.wall
    ):
        parser.error(
            "Remote submission requires the immutable checkout, prior run, and wall minutes"
        )
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    stage_file(remote, path, f"{workspace}/runs/{NAMESPACE}/{cell}")
    result = subprocess.check_output(
        [
            *remote.ssh,
            "python3",
            f"{workspace}/checkouts/{args.commit}/scripts/task24_submit.py",
            "--cell",
            cell,
            "--prior",
            args.prior,
            "--stage",
            args.stage,
            "--wall",
            str(args.wall),
        ],
        text=True,
    )
    print(result)


if __name__ == "__main__":
    main()
