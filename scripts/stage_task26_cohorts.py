"""Stage one frozen candidate bundle for isolated CPU verification."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from stage_task24 import stage_file

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json, file_hash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--prior", required=True)
    parser.add_argument("--wall", type=int, default=180)
    args = parser.parse_args()
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        parser.error("Expected an immutable checkout commit")
    source = args.input / "candidates.json.gz"
    template = read_json(args.receipt)["identity"]
    identity = {
        "stage": "cohort",
        "candidate_sha256": file_hash(source),
        "template_identity": template,
        "checkpoint_identity": template,
    }
    path = args.input / "manifest.json"
    manifest = {"identity": identity, "identity_sha256": digest(identity), "seed": 2026}
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("Changed candidate freeze")
    atomic_json(path, manifest)
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    destination = f"{workspace}/runs/repair-selfplay-2026-task26-v1/cohorts"
    stage_file(remote, source, destination)
    stage_file(remote, path, destination)
    subprocess.run(
        [
            *remote.ssh,
            "python3",
            f"{workspace}/checkouts/{args.commit}/scripts/task25_submit.py",
            "--cell",
            "cohorts",
            "--prior",
            args.prior,
            "--stage",
            "cohort",
            "--wall",
            str(args.wall),
            "--task",
            "26",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
