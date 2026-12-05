"""Stage a frozen historical, seed-replication, or fresh-cohort evaluation."""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path

from stage_task24 import stage_file

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.refinement_evaluation import balanced_selection
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task21 import PdbRepository
from selfplay_opsd.task24 import episode_limits, frozen_order
from selfplay_opsd.task25 import arm_for, config_class

FRESH = ("fresh_single", "fresh_cross_source", "fresh_multiple")
TRANSFER = ("ood_source", "ood_complexity")
METHODS = ("Initial", "Control", "A", "Aprime", "B", "C", "D")


def manifest_for(args: argparse.Namespace) -> dict:
    receipt = read_json(args.receipt)
    parent = receipt["identity"]
    cfg = config_class(args.method, parent["study"]).read(args.control)
    if (
        receipt["episodes"] != (0 if args.method == "Initial" else args.exposure)
        or parent["arm"] != arm_for(args.method)
        or parent["science"] != cfg.science
        or (args.method == "Aprime") != (cfg.calibrated_ungated_scale is not None)
    ):
        raise ValueError("The endpoint, control, and requested method do not match")
    if not re.fullmatch(
        r"[a-zA-Z0-9-]+/checkpoints/[0-9]{6}", args.checkpoint.removeprefix(parent["study"] + "/")
    ):
        raise ValueError("Checkpoint path must be relative to its verified study root")
    if Path(args.checkpoint).name != receipt["checkpoint"]:
        raise ValueError("Checkpoint path does not identify the endpoint receipt")
    if args.split == "primary_final":
        repository = PdbRepository(args.dataset)
        if repository.hash != parent["data"]:
            raise ValueError("Frozen primary bundle differs from the training record")
        cases = [(task.task_id, oracle.provenance) for task, oracle in repository.tasks(args.split)]
        if len(cases) != 64:
            raise ValueError("Primary cohort differs from the frozen 64 tasks")
        cohort = {}
    else:
        if not args.cohort:
            raise ValueError("Transfer and fresh cells require a checked cohort receipt")
        cases = [
            (row["task"]["task_id"], row["oracle"]["provenance"])
            for row in read_json(args.cohort)["cohorts"][args.split]
        ]
        root = (
            "repair-selfplay-2026-task26-v1/cohorts"
            if args.split in FRESH
            else "repair-selfplay-2026-task23-eval-v1/ood-validation"
        )
        if args.split in FRESH and args.cohort.name != "audited.json":
            raise ValueError("Fresh evaluation requires the family-audited qualification receipt")
        cohort = {
            "ood_relative": f"{root}/{args.cohort.name}",
            "ood_sha256": file_hash(args.cohort),
        }
    if args.balanced and (args.split != "fresh_single" or args.budget != "generous"):
        raise ValueError("The balanced subset is the predefined fresh Generous fallback")
    if args.balanced:
        order = balanced_selection(
            [(p["family_id"], t, p["source_dataset"], p["bug_type"]) for t, p in cases], 64
        )
    else:
        order = frozen_order((p["family_id"], t) for t, p in cases)
    if not order:
        raise ValueError("The requested frozen cohort has no accepted task")
    context = 24576 if args.budget == "generous" else None
    physical, advertised = episode_limits(cfg.episode, args.budget, context)
    template = read_json(args.template_receipt)["identity"] if args.template_receipt else parent
    identity = {
        "kind": args.budget,
        "split": args.split,
        "context": context,
        "subset": False,
        "balanced_count": 64 if args.balanced else None,
        "inference_seed": 26001 if args.split in FRESH else None,
        "training_seed": cfg.seed,
        **({"exposure": 1024} if receipt["episodes"] == 1024 else {}),
        "tasks": order,
        "enforced": physical.model_dump(mode="json"),
        "advertised": advertised.model_dump(mode="json"),
        "trace_version": 1,
        "method": args.method,
        "checkpoint_relative": args.checkpoint,
        "checkpoint_identity": parent,
        "template_identity": template,
        "checkpoint_sha256": receipt["checkpoint_sha256"],
        "snapshot": receipt["snapshot"],
        "control_sha256": file_hash(args.control),
        **cohort,
    }
    control_location = args.remote_control
    if not (
        re.fullmatch(r"configs/[a-zA-Z0-9-]+\.json", control_location)
        or re.fullmatch(r"/runs/[a-zA-Z0-9-]+/[a-zA-Z0-9-]+/control\.json", control_location)
    ):
        raise ValueError("Expected a tracked historical control or a frozen run control")
    return {
        "identity": identity,
        "identity_sha256": digest(identity),
        "control": control_location,
        "seed": cfg.seed,
        "method": args.method,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--budget", choices=("original", "generous"), required=True)
    parser.add_argument("--split", choices=("primary_final", *FRESH, *TRANSFER), required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--template-receipt", type=Path)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--remote-control", required=True)
    parser.add_argument("--dataset", type=Path, default=Path("data/task21/pdb-solver-v1"))
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--balanced", action="store_true")
    parser.add_argument("--exposure", type=int, choices=(512, 1024), default=512)
    parser.add_argument("--commit")
    parser.add_argument("--prior")
    parser.add_argument("--stage", choices=("eval", "offline"), default="eval")
    parser.add_argument("--wall", type=int, default=240)
    args = parser.parse_args()
    manifest = manifest_for(args)
    cell = f"{args.split.replace('_', '-')}-{args.budget}-{args.method}-{manifest['seed']}-{manifest['identity_sha256'][:12]}"
    task = 27 if args.exposure == 1024 else 25 if args.split == "primary_final" else 26
    path = Path(f"runs/task{task}") / cell / "manifest.json"
    if path.is_file() and read_json(path) != manifest:
        raise ValueError("Evaluation directory has a different frozen identity")
    atomic_json(path, manifest)
    print(path)
    if args.commit is None:
        return
    if not re.fullmatch(r"[a-f0-9]{40}", args.commit) or not args.prior:
        parser.error(
            "Remote submission requires the immutable checkout and historical controller ID"
        )
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    stage_file(remote, path, f"{workspace}/runs/repair-selfplay-2026-task{task}-v1/{cell}")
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
            args.stage,
            "--wall",
            str(args.wall),
            "--task",
            str(task),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
