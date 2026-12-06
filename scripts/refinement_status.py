"""Fetch small refinement receipts and reconcile actual allocation and checkpoint evidence."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from pathlib import Path

from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.storage import atomic_json

REMOTE = r"""
import hashlib, json, os, re, subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])
out = {}
for folder in sorted(p for p in root.glob("*") if p.is_dir()):
    data = {}
    for name in ("manifest.json", "control.json", "complete.json", "complete-offline.json",
                 "complete-main.json", "allocations.json", "state/health.json",
                 "telemetry.json", "complete-utility.json", "complete-verifier.json", "complete-gates.json"):
        path = folder / name
        if folder.name == "cohorts" and name == "complete.json" and sys.argv[3] == "skip-cohort":
            continue
        if path.is_file():
            data[name] = json.loads(path.read_text())
    for path in sorted((folder / "iterations").glob("*.json")):
        data[str(path.relative_to(folder))] = json.loads(path.read_text())
    for path in sorted((folder / "evaluation").glob("*/dev_monitor/summary.json")):
        data[str(path.relative_to(folder))] = json.loads(path.read_text())
    done = data.get("complete-main.json")
    if done and sys.argv[2] == "verify":
        if not re.fullmatch(r"[0-9]{6}", done["checkpoint"]):
            raise ValueError("Invalid checkpoint directory")
        path = folder / "checkpoints" / done["checkpoint"]
        def sha(file):
            value = hashlib.sha256()
            with file.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(block)
            return value.hexdigest()
        marker = json.loads((path / "complete.json").read_text())
        metadata = json.loads((path / "metadata.json").read_text())
        if (sha(path / "complete.json") != done["checkpoint_sha256"] or
            metadata["identity"] != done["identity"] or metadata["episodes"] != done["episodes"] or
            metadata["snapshot"] != done["snapshot"] or "state.pt" not in marker["files"] or
            any(Path(name).name != name or sha(path / name) != expected
                for name, expected in marker["files"].items())):
            raise ValueError(f"Completed checkpoint {folder.name} failed integrity verification")
        data["endpoint-verified.json"] = done | {"files": marker["files"], "relative_path": str(path.relative_to(root.parent))}
    if data:
        out[folder.name] = data
jobs = sorted({str(row["job"]) for cell in out.values()
               for row in cell.get("allocations.json", []) if "job" in row})
records = []
if jobs:
    result = subprocess.check_output(
        ["sacct", "-nP", "-j", ",".join(jobs),
         "-o", "JobIDRaw,State,ExitCode,ElapsedRaw,AllocTRES,Start,End"], text=True)
    records = [line.split("|") for line in result.splitlines()]
print(json.dumps({"cells": out, "scheduler": records}))
"""


def rows_for(result: dict) -> list[dict]:
    scheduler = {row[0]: row[1:] for row in result["scheduler"]}
    rows = []
    seen = set()
    for cell, values in sorted(result["cells"].items()):
        for attempt in values.get("allocations.json", []):
            job = str(attempt.get("job", ""))
            if job in seen:
                raise ValueError("An allocation appears in multiple ledger entries")
            if job:
                seen.add(job)
            state, code, elapsed, tres, start, end = scheduler.get(
                job, ["UNKNOWN", "", "0", "", "", ""]
            )
            step = scheduler.get(job + (".2" if int(attempt["gpus"]) else ".1"), [])
            if not step:
                step = scheduler.get(job + ".batch", [])
            gpus = int(attempt["gpus"])
            actual_gpus = re.search(r"(?:^|,)gres/gpu=(\d+)", tres)
            counted = int(actual_gpus.group(1)) if actual_gpus else gpus
            rows.append(
                {
                    "cell": cell,
                    "job": job or None,
                    "stage": attempt["stage"],
                    "state": state,
                    "exit_code": code,
                    "elapsed_seconds": int(elapsed or 0),
                    "gpus": counted,
                    "gpu_seconds": int(elapsed or 0) * counted,
                    "main_state": step[0] if step else state,
                    "main_exit_code": step[1] if step else code,
                    "start": start,
                    "end": end,
                    "commit": attempt["commit"],
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=int, choices=(25, 26, 27, 28), required=True)
    parser.add_argument("--verify-endpoints", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    local = args.output or Path(f"runs/task{args.task}")
    remote = YaleSSH()
    context = remote.call("context")
    workspace = (
        f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
    )
    result = json.loads(
        subprocess.check_output(
            [
                *remote.ssh,
                "python3",
                "-",
                f"{workspace}/runs/repair-selfplay-2026-task{args.task}-v1",
                "verify" if args.verify_endpoints else "status",
                "skip-cohort" if (local / "cohorts/complete.json").is_file() else "read-cohort",
            ],
            input=REMOTE,
            text=True,
        )
    )
    accounting = rows_for(result)
    for cell, values in result["cells"].items():
        for name, value in values.items():
            atomic_json(local / cell / name, value)
    atomic_json(local / "accounting.json", accounting)
    for row in accounting:
        print(row["cell"], row["stage"], row["job"], row["state"], row["gpu_seconds"])


if __name__ == "__main__":
    main()
