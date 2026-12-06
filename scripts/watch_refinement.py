"""Reconcile the live replication and admit its matched evaluations as evidence arrives."""

from __future__ import annotations

import argparse
import fcntl
import subprocess
import sys
import time
from itertools import product
from pathlib import Path

from selfplay_opsd.core import read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json
from selfplay_opsd.task25 import CORE, MATRIX, arm_for

ACTIVE = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "SUSPENDED", "REQUEUED", "UNKNOWN"}
PRIOR = {
    (2026, "Initial"): "237fb774dc01bcce763e228c",
    (2026, "Control"): "237fb774dc01bcce763e228c",
    (2026, "A"): "e1278a8956cde4249f8c9497",
    (2026, "B"): "bd6538a8448ad6423b69bead",
    (2026, "Aprime"): "e1278a8956cde4249f8c9497",
    (2027, "Control"): "09c37760aad43848c1591a61",
    (2027, "A"): "09e87387be4df8df15ec5f17",
    (2027, "B"): "f66fd05309d2ffa381c24ace",
    (2027, "Aprime"): "09e87387be4df8df15ec5f17",
    (2027, "C"): "71d9e0d5d819cc6d06861be9",
    (2027, "D"): "b62da8d03c9221f029019a2f",
}
GENEROSITY = ("Control", "B", "Aprime")


def invoke(script: str, *args: str) -> str:
    return subprocess.check_output(
        [sys.executable, f"scripts/{script}.py", *args], text=True, timeout=300
    )


def fetch(task: int, *, verify: bool = False) -> list[dict]:
    suffix = ("--verify-endpoints",) if verify else ()
    invoke("refinement_status", "--task", str(task), *suffix)
    return read_json(Path(f"runs/task{task}/accounting.json"))


def historical(args, method: str, seed: int) -> tuple[Path, Path, str, Path]:
    if method == "Aprime":
        root = args.task24 / "evaluations" / f"A-seed{seed}"
        receipt = root / "complete-main.json"
        return (
            receipt,
            root / "control.json",
            f"/runs/repair-selfplay-2026-task24-v1/A-seed{seed}/control.json",
            args.task21 / f"final-{seed}-A-endpoint-verified.json",
        )
    arm = arm_for(method)
    exposure = "base" if method == "Initial" else "endpoint"
    receipt = args.task21 / f"final-{seed}-{arm}-{exposure}-verified.json"
    config = f"configs/task21-main{'-2027' if seed == 2027 else ''}.json"
    template = args.task21 / f"final-{seed}-{arm}-endpoint-verified.json"
    return receipt, Path(config), config, template


def verify_checkpoints_if_needed(status: list[dict]) -> None:
    for row in status:
        if row["stage"] != "train" or row["state"] in ACTIVE:
            continue
        root = Path("runs/task25") / row["cell"]
        marker = root / "complete-main.json"
        if marker.is_file() and not (root / "endpoint-verified.json").is_file():
            fetch(25, verify=True)
            return


def reconcile_evaluation(
    args, method, seed, budget, split, status, cohort=None, *, offline=False
) -> bool:
    candidates = [
        (folder, read_json(folder / "manifest.json"))
        for folder in Path("runs/task25" if split == "primary_final" else "runs/task26").glob("*")
        if folder.is_dir() and (folder / "manifest.json").is_file()
    ]
    matches = [
        folder
        for folder, manifest in candidates
        if (
            manifest["identity"].get("method"),
            manifest["identity"].get("training_seed"),
            manifest["identity"].get("kind"),
            manifest["identity"].get("split"),
        )
        == (method, seed, budget, split)
    ]
    if len(matches) > 1:
        scheduled = [
            folder
            for folder in matches
            if (folder / "complete.json").is_file()
            or any(row["cell"] == folder.name for row in status)
        ]
        if len(scheduled) != 1:
            raise ValueError("Multiple manifests claim the same scheduled evaluation")
        matches = scheduled
    if matches:
        root = matches[0]
        marker = root / ("complete-offline.json" if offline else "complete.json")
        if marker.is_file():
            return True
        latest = [
            row
            for row in status
            if row["cell"] == root.name and row["stage"] == ("offline" if offline else "eval")
        ]
        if latest and latest[-1]["state"] in ACTIVE:
            return False
        if latest and latest[-1]["state"] not in {"COMPLETED", "TIMEOUT", "PREEMPTED", "NODE_FAIL"}:
            return False
        if offline:
            # Reuse the exact inference identity, including historical manifest versions.
            # Reconstructing it with current defaults can create a different cell.
            if not (root / "complete.json").is_file():
                return False
            remote = YaleSSH()
            context = remote.call("context")
            workspace = f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
            task = 25 if split == "primary_final" else 26
            print(
                subprocess.check_output(
                    [
                        *remote.ssh,
                        "python3",
                        f"{workspace}/checkouts/{args.eval_commit}/scripts/task25_submit.py",
                        "--cell",
                        root.name,
                        "--prior",
                        PRIOR[min(seed, 2027), method],
                        "--stage",
                        "offline",
                        "--wall",
                        "240",
                        "--task",
                        str(task),
                    ],
                    text=True,
                    timeout=300,
                ).strip(),
                flush=True,
            )
            return False
    if seed > 2027:
        root = Path("runs/task25") / f"{method}-seed{seed}"
        receipt = root / "endpoint-verified.json"
        if not receipt.is_file():
            return False
        checkpoint = read_json(receipt)["relative_path"]
        control, remote_control = (
            root / "control.json",
            f"/runs/repair-selfplay-2026-task25-v1/{root.name}/control.json",
        )
        template = (
            args.c_d_receipts / f"{method}-seed2027.json"
            if method in {"C", "D"}
            else args.task21 / f"final-2027-{arm_for(method)}-endpoint-verified.json"
        )
    else:
        receipt, control, remote_control, template = historical(args, method, seed)
        parent = read_json(receipt)
        checkpoint = f"{parent['identity']['study']}/{arm_for(method)}-seed{seed}/checkpoints/{parent['checkpoint']}"
    historical_seed = min(seed, 2027)
    cmd = [
        "--method",
        method,
        "--budget",
        budget,
        "--split",
        split,
        "--receipt",
        str(receipt),
        "--template-receipt",
        str(template),
        "--checkpoint",
        checkpoint,
        "--control",
        str(control),
        "--remote-control",
        remote_control,
        "--dataset",
        str(args.dataset),
        "--commit",
        args.eval_commit,
        "--prior",
        PRIOR[historical_seed, method],
        "--stage",
        "offline" if offline else "eval",
    ]
    if cohort:
        cmd.extend(("--cohort", str(cohort)))
    print(invoke("stage_refinement_evaluation", *cmd).strip(), flush=True)
    return False


def terminal_training(args, status: list[dict]) -> bool:
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    free = int(
        subprocess.check_output(
            [*remote.ssh, "python3", "-", workspace],
            input="import os, sys; print(os.statvfs(sys.argv[1]).f_favail)",
            text=True,
            timeout=20,
        )
    )
    if free < 2000:
        print(
            f"Storage headroom check deferred additional jobs at {free} file slots",
            flush=True,
        )
        return False
    last = {row["cell"]: row for row in status if row["stage"] == "train"}
    for seed, methods in MATRIX.items():
        if seed > 2028 and any(
            not (
                Path("runs/task25") / f"{method}-seed{seed - 1}" / "endpoint-verified.json"
            ).is_file()
            for method in CORE
        ):
            continue
        for method in methods:
            cell = f"{method}-seed{seed}"
            root = Path("runs/task25") / cell
            if (root / "endpoint-verified.json").is_file():
                continue
            recorded = last.get(cell)
            if recorded:
                if recorded["state"] in ACTIVE or (root / "complete-main.json").is_file():
                    continue
                if recorded["state"] not in {"TIMEOUT", "PREEMPTED", "NODE_FAIL", "COMPLETED"}:
                    continue
                health = root / "state/health.json"
                if recorded["state"] == "COMPLETED" and (
                    not health.is_file() or read_json(health)["phase"] != "stopped"
                ):
                    continue
                # Existing trainer restore verifies full state and recorded trajectories; also
                # verify checkpoint files before spending a recovery allocation.
                if not verified_recovery(remote, workspace, cell):
                    continue
            elif seed == 2028:
                continue
            receipt = (
                args.c_d_receipts / f"{method}-seed2027.json"
                if method in {"C", "D"}
                else args.task21 / f"final-2027-{arm_for(method)}-endpoint-verified.json"
            )
            print(
                invoke(
                    "stage_task25",
                    "--method",
                    method,
                    "--seed",
                    str(seed),
                    "--receipt",
                    str(receipt),
                    "--commit",
                    recorded["commit"] if recorded else args.training_commit,
                    "--prior",
                    PRIOR[2027, method],
                ).strip(),
                flush=True,
            )

    return True


RECOVERY = """
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1])
latest=root/"checkpoints/latest.json"
if not latest.is_file():
 print("false")
else:
 pointer=json.loads(latest.read_text())
 path=(latest.parent/pointer["path"]).resolve()
 assert path.parent==latest.parent.resolve() and path.name.isdigit()
 marker=json.loads((path/"complete.json").read_text())
 def sha(p):
  h=hashlib.sha256()
  with p.open("rb") as s:
   for block in iter(lambda:s.read(1048576), b""):
    h.update(block)
  return h.hexdigest()
 rec=json.loads((path/"metadata.json").read_text())
 manifest=json.loads((root/"manifest.json").read_text())["identity"]
 assert rec["identity"]["science"]==manifest["science"]
 assert "state.pt" in marker["files"] and all(Path(n).name==n and sha(path/n)==v for n,v in marker["files"].items())
 entry=rec["batch"]
 assert entry is None or sha(root/"batches"/entry["path"])==entry["sha256"]
 print("true")
"""


def verified_recovery(remote: YaleSSH, workspace: str, cell: str) -> bool:
    check = subprocess.check_output(
        [*remote.ssh, "python3", "-", f"{workspace}/runs/repair-selfplay-2026-task25-v1/{cell}"],
        input=RECOVERY,
        text=True,
        timeout=300,
    )
    return check.strip() == "true"


def utility_panel(args, cohort: Path) -> bool:
    probes = read_json(cohort)["cohorts"]
    if len(probes["probe_ce"]) < 24:
        print("Task 28 awaits a larger verified independent CE probe.", flush=True)
        return False
    status = fetch(28)
    complete = True
    for seed, episodes in product((2026, 2027), (128, 384)):
        cell = f"B-seed{seed}-{episodes}"
        folder = Path("runs/task28") / cell
        stages = ["utility"]
        if episodes == 384 and probes["probe_verify"]:
            stages.append("verify-utility")
        for stage in stages:
            marker = folder / (
                "complete-verifier.json" if stage == "verify-utility" else "complete-utility.json"
            )
            if marker.is_file():
                continue
            complete = False
            if stage == "verify-utility" and not (folder / "complete-utility.json").is_file():
                continue
            prior = [item for item in status if item["cell"] == cell and item["stage"] == stage]
            if prior and (
                prior[-1]["state"] in ACTIVE
                or prior[-1]["state"] not in {"COMPLETED", "PREEMPTED", "TIMEOUT", "NODE_FAIL"}
            ):
                continue
            options = ("--verify-utility",) if stage != "utility" else ()
            print(
                invoke(
                    "stage_refinement_replay",
                    "--task",
                    "28",
                    "--seed",
                    str(seed),
                    "--episodes",
                    str(episodes),
                    "--receipt",
                    str(args.task21 / f"final-{seed}-B-endpoint-verified.json"),
                    "--prior",
                    PRIOR[seed, "B"],
                    "--commit",
                    args.eval_commit,
                    "--cohort",
                    str(cohort),
                    *options,
                ).strip(),
                flush=True,
            )
    return complete


def offline_panel(args, status: list[dict], *, task: int, cohort: Path | None = None) -> bool:
    ready = True
    cells = {
        row["cell"]
        for row in status
        if row["stage"] == "eval"
        and row["main_state"] == "COMPLETED"
        and row["main_exit_code"] == "0:0"
    }
    for cell in sorted(cells):
        root = Path(f"runs/task{task}") / cell
        if not (root / "complete.json").is_file():
            continue
        identity = read_json(root / "manifest.json")["identity"]
        split = identity["split"]
        evidence = (
            cohort
            if split.startswith("fresh_")
            else args.task24.parent / "task23/ood-validation/complete.json"
            if split.startswith("ood_")
            else None
        )
        if split.startswith("fresh_") and not evidence:
            continue
        ready &= reconcile_evaluation(
            args,
            identity["method"],
            identity["training_seed"],
            identity["kind"],
            split,
            status,
            evidence,
            offline=True,
        )
    return ready


def tick(args) -> bool:
    train, fresh = fetch(25), fetch(26)
    verify_checkpoints_if_needed(train)
    if not terminal_training(args, train):
        return False
    ready = True
    for seed, methods in MATRIX.items():
        for method in methods:
            for budget in ("original", "generous") if method in GENEROSITY else ("original",):
                finished = reconcile_evaluation(args, method, seed, budget, "primary_final", train)
                ready &= finished
    qualification = Path("runs/task26/cohorts/complete.json")
    if not qualification.is_file():
        offline_panel(args, fresh, task=26)
        return False
    cohort = qualification.with_name("audited.json")
    audited_marker = cohort.with_suffix(".staged")
    if not audited_marker.is_file():
        print(
            invoke(
                "audit_refinement_cohort",
                "--qualification",
                str(qualification),
                "--historical-data",
                str(args.dataset.parents[1]),
                "--output",
                str(cohort),
                "--stage",
            ).strip(),
            flush=True,
        )
        audited_marker.touch()
    utility_ready = utility_panel(args, cohort)
    panel = [("Initial", 2026), *product(CORE, (2026, 2027, 2028, 2029, 2030))]
    for split in ("fresh_single", "fresh_cross_source", "fresh_multiple"):
        if not read_json(cohort)["cohorts"][split]:
            continue
        targets = (
            panel
            if split == "fresh_single"
            else [(method, seed) for method, seed in panel if seed <= 2028]
        )
        split_ready = True
        for method, seed in targets:
            finished = reconcile_evaluation(args, method, seed, "original", split, fresh, cohort)
            split_ready &= finished
        ready &= split_ready
        # Additional cohorts follow the predefined three-seed fresh single panel.
        if split == "fresh_single" and any(
            not (Path("runs/task25") / f"{method}-seed2028" / "endpoint-verified.json").is_file()
            for method in CORE
        ):
            break
    for method, seed in product(GENEROSITY, (2026, 2027, 2028, 2029, 2030)):
        if any(
            row["cell"].startswith(f"fresh-single-original-{method}-{seed}-")
            and row["main_state"] == "COMPLETED"
            for row in fresh
        ):
            ready &= reconcile_evaluation(
                args, method, seed, "generous", "fresh_single", fresh, cohort
            )
        else:
            ready = False
    return (
        offline_panel(args, train, task=25)
        & offline_panel(args, fresh, task=26, cohort=cohort)
        & ready
        & utility_ready
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task21", type=Path, required=True)
    parser.add_argument("--task24", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--c-d-receipts", type=Path, default=Path("runs/task25/historical"))
    parser.add_argument("--training-commit", required=True)
    parser.add_argument("--eval-commit", required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    with Path("runs/task25/watcher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        while True:
            try:
                done = tick(args)
            except (RuntimeError, subprocess.SubprocessError, ValueError) as exc:
                if not args.watch:
                    raise
                print(
                    time.strftime("%Y-%m-%d %H:%M:%S"),
                    type(exc).__name__,
                    str(exc)[-900:],
                    flush=True,
                )
                done = False
            atomic_json(
                Path("runs/task25/watcher-status.json"), {"time": time.time(), "complete": done}
            )
            if done or not args.watch:
                return
            time.sleep(180)


if __name__ == "__main__":
    main()
