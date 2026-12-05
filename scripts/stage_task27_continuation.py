"""Stage one optional exact-state 512-to-1,024 continuation."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from stage_task24 import stage_file

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task25 import arm_for, config_class
from selfplay_opsd.task27 import NAMESPACE


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("Control", "B", "Aprime"), required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--remote-control", required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--template-receipt", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--prior", required=True)
    parser.add_argument("--wall", type=int, default=1440)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit) or not re.fullmatch(
        r"[a-zA-Z0-9-]+/[a-zA-Z0-9-]+/checkpoints/[0-9]{6}", args.checkpoint
    ):
        parser.error("Expected immutable checkout and run-relative checkpoint")
    if not (
        re.fullmatch(r"configs/[a-zA-Z0-9-]+\.json", args.remote_control)
        or re.fullmatch(r"/runs/[a-zA-Z0-9-]+/[a-zA-Z0-9-]+/control\.json", args.remote_control)
    ):
        parser.error("Expected an immutable or frozen historical control path")
    receipt = read_json(args.receipt)
    parent = receipt["identity"]
    cfg = config_class(args.method, parent["study"]).read(args.control)
    if (
        parent["arm"] != arm_for(args.method)
        or parent["science"] != cfg.science
        or receipt["episodes"] != 512
        or Path(args.checkpoint).name != receipt["checkpoint"]
    ):
        raise ValueError("Continuation requires the matching historical endpoint")
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    parent_marker = Path(args.checkpoint).parent.parent / "complete-main.json"
    parent_hash = subprocess.check_output(
        [*remote.ssh, "sha256sum", f"{workspace}/runs/{parent_marker}"], text=True
    ).split()[0]
    identity = {
        "checkpoint_identity": parent,
        "template_identity": read_json(args.template_receipt)["identity"],
        "checkpoint_relative": args.checkpoint,
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "parent_marker_sha256": parent_hash,
        "control_sha256": file_hash(args.control),
    }
    manifest = {
        "identity": identity,
        "identity_sha256": digest(identity),
        "seed": cfg.seed,
        "method": args.method,
        "parent_control": args.remote_control,
    }
    cell = f"{args.method}-seed{cfg.seed}"
    path = Path("runs/task27") / cell / "manifest.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("Continuation lineage already pinned differently")
    atomic_json(path, manifest)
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
            "--task",
            "27",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
