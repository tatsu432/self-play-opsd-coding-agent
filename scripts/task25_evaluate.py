"""Run the frozen Original or Generous evaluation with compact resumable receipts."""

from __future__ import annotations

import os
import signal
from pathlib import Path

from task24_experiment import run

from selfplay_opsd.refinement_evaluation import EvaluationRecords


def evaluate(output: Path, *, offline: bool) -> None:
    if (
        not output.is_dir()
        or os.environ.get("SLURM_JOB_ACCOUNT") != "cpsc4880"
        or not os.getenv("SLURM_JOB_ID")
        or not os.getenv("SELFPLAY_WORKER_TOKEN")
        or os.getenv("SELFPLAY_ALLOCATED_GPU_COUNT", "0") != ("0" if offline else "1")
    ):
        raise RuntimeError("Evaluation needs the guarded Yale worker and matching allocation")
    signal.signal(signal.SIGTERM, lambda *_: None)
    signal.signal(signal.SIGUSR1, lambda *_: None)
    marker = output / ("complete-offline.json" if offline else "complete.json")
    if marker.is_file():
        return
    records = EvaluationRecords(output / "records.sqlite")
    try:
        run(output, 0, offline=offline, probe=False, records=records)
    finally:
        records.close()
