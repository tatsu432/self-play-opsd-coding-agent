"""Build content-addressed Task 24 cells from audited receipts and frozen cohorts."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from task23_experiment import NAMESPACE as TASK23

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task21 import PdbRepository, Task21Control
from selfplay_opsd.task22 import Task22Control
from selfplay_opsd.task24 import (
    BUDGETS,
    CONTEXT_CAPS,
    DECODING_SEEDS,
    NAMESPACE,
    episode_limits,
    frozen_order,
    parity_digest,
)


def stage_file(remote: YaleSSH, file: Path, directory: str) -> None:
    subprocess.run([*remote.ssh, "mkdir", "-p", directory], check=True)
    path = f"{directory}/{file.name}"
    proc = subprocess.run([*remote.ssh, "sha256sum", path], capture_output=True, text=True)
    if not proc.returncode:
        if proc.stdout.split()[0] != file_hash(file):
            raise ValueError("Existing remote input differs from frozen local input")
    else:
        remote.rsync(file, path)


def evaluation_manifest(args: argparse.Namespace) -> dict:
    receipt = read_json(args.receipt)
    parent = receipt["identity"]
    config_class = Task22Control if args.method in {"C", "D"} else Task21Control
    cfg = config_class.read(args.control)
    if parent["science"] != cfg.science or receipt["episodes"] != (
        0 if args.method == "Initial" else 512
    ):
        raise ValueError("Checkpoint and control are not the matched frozen endpoint")
    expected_arm = {"Initial": "control", "Control": "control", "Aprime": "A"}.get(
        args.method, args.method
    )
    if parent["arm"] != expected_arm or (args.method == "Aprime") != (
        cfg.calibrated_ungated_scale is not None
    ):
        raise ValueError("Requested method differs from the source checkpoint")
    repository = PdbRepository(args.dataset)
    if repository.hash != parent["data"]:
        raise ValueError("Dataset differs from frozen checkpoint")
    cohort = {}
    if args.split == "primary_final":
        pairs = [
            (oracle.provenance["family_id"], task.task_id)
            for task, oracle in repository.tasks(args.split)
        ]
        if len(pairs) != 64:
            raise ValueError("Primary cohort must match the frozen 64 tasks")
    else:
        cohort = {
            "ood_relative": f"{TASK23}/ood-validation/complete.json",
            "ood_sha256": file_hash(args.transfer),
        }
        cases = read_json(args.transfer)["cohorts"][args.split]
        if len(cases) != {"ood_source": 17, "ood_complexity": 32}[args.split]:
            raise ValueError("Transfer cohort differs from the frozen dataset size")
        pairs = [
            (row["oracle"]["provenance"]["family_id"], row["task"]["task_id"]) for row in cases
        ]
    subset = args.kind in {"p2", "p3"} or args.inference_seed is not None
    if subset and args.split != "primary_final":
        raise ValueError("The prespecified decoding and factorial cells use the primary subset")
    physical, advertised = episode_limits(cfg.episode, args.kind, args.context)
    template = read_json(args.template_receipt)["identity"] if args.template_receipt else parent
    identity = {
        "kind": args.kind,
        "split": args.split,
        "context": args.context,
        "inference_seed": args.inference_seed,
        "subset": subset,
        "tasks": frozen_order(pairs, subset=subset),
        "enforced": physical.model_dump(mode="json"),
        "advertised": advertised.model_dump(mode="json"),
        "trace_version": 1,
        "method": args.method,
        "training_seed": cfg.seed,
        "checkpoint_relative": f"{parent['study']}/{parent['arm']}-seed{cfg.seed}/checkpoints/{receipt['checkpoint']}",
        "checkpoint_identity": parent,
        "template_identity": template,
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "snapshot": receipt["snapshot"],
        "control_sha256": file_hash(args.control),
        **cohort,
    }
    if args.parity_archive:
        identity["archived_parity"] = {
            task: parity_digest(read_json(args.parity_archive / f"{task}.json")["repair"])
            for task in identity["tasks"][:8]
        }
    control_location = str(args.control)
    if args.method == "Aprime":
        control_location = f"/runs/{NAMESPACE}/A-seed{cfg.seed}/control.json"
    elif not args.control.is_relative_to("configs"):
        raise ValueError("Historical controls must use the immutable checkout config path")
    return {
        "identity": identity,
        "identity_sha256": digest(identity),
        "control": control_location,
        "seed": cfg.seed,
        "method": args.method,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=BUDGETS, required=True)
    parser.add_argument(
        "--split",
        choices=("primary_final", "ood_source", "ood_complexity"),
        default="primary_final",
    )
    parser.add_argument("--context", type=int, choices=CONTEXT_CAPS)
    parser.add_argument(
        "--method", choices=("Initial", "Control", "A", "Aprime", "B", "C", "D"), required=True
    )
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--template-receipt", type=Path)
    parser.add_argument("--dataset", type=Path, default=Path("data/task21/pdb-solver-v1"))
    parser.add_argument(
        "--transfer", type=Path, default=Path("runs/task23/ood-validation/complete.json")
    )
    parser.add_argument("--inference-seed", choices=DECODING_SEEDS, type=int)
    parser.add_argument("--parity-archive", type=Path)
    parser.add_argument("--commit")
    parser.add_argument("--prior")
    parser.add_argument("--stage", choices=("probe", "eval", "offline"), default="eval")
    parser.add_argument("--limit", type=int, choices=(0, 8), default=0)
    parser.add_argument("--wall", type=int)
    args = parser.parse_args()
    if args.parity_archive and (
        args.kind != "original"
        or args.limit != 8
        or args.stage != "eval"
        or args.split != "primary_final"
        or args.inference_seed is not None
    ):
        parser.error("Parity replays the first eight matched historical Original tasks")
    if (
        args.kind in {"original", "relaxed"}
        and args.inference_seed is None
        and args.method != "Aprime"
        and not args.parity_archive
    ):
        parser.error("Matched archival budgets are reused for historical checkpoints")
    manifest = evaluation_manifest(args)
    cell = f"{args.kind}-{manifest['seed']}-{args.method}-{manifest['identity_sha256'][:16]}"
    path = Path("runs/task24/evaluations") / cell / "manifest.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("Existing evaluation cell has a different manifest")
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
    command = [
        *remote.ssh,
        "python3",
        f"{workspace}/checkouts/{args.commit}/scripts/task24_submit.py",
        "--cell",
        cell,
        "--prior",
        args.prior,
        "--stage",
        args.stage,
        "--limit",
        str(args.limit),
        "--wall",
        str(args.wall),
    ]
    print(json.dumps(json.loads(subprocess.check_output(command, text=True)), indent=2))


if __name__ == "__main__":
    main()
