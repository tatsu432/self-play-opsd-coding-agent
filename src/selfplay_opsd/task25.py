"""Frozen replication controls and identities for the matched PDB study."""

from __future__ import annotations

from pydantic import model_validator

from selfplay_opsd.task21 import Task21Control
from selfplay_opsd.task22 import Task22Control
from selfplay_opsd.task27 import NAMESPACE as CONTINUATION
from selfplay_opsd.task27 import ContinuationControl

NAMESPACE = "repair-selfplay-2026-task25-v1"
A_PRIME = 0.04477905977177654
CALIBRATION_SHA256 = "0c676be91ca47c478386bde8970ed90bc119ae96ca0ffc0f1819ce0280e2ba6d"
REFERENCE_SHA256 = "0258d5deb768bdda095499cb3fce3e01933eedb022c42245630b2a8be4682aea"
REFERENCE_TOKENS = "6f2c358ad826ae8ba5d3181d49ac4eb6fe11654dd87e8264366d540dd121ff7e"
CONTRASTS = (
    ("B", "Control"),
    ("Aprime", "B"),
    ("Aprime", "Control"),
    ("Aprime", "A"),
    ("B", "A"),
    ("C", "B"),
    ("D", "C"),
)
CORE = ("Control", "A", "B", "Aprime")
MATRIX = {2028: (*CORE, "C", "D"), 2029: CORE, 2030: CORE}
RUNTIME_KEYS = (
    "image",
    "worker_image",
    "packages",
    "model",
    "model_revision",
    "tokenizer_revision",
    "device",
)


class ReplicationAlignmentControl(Task22Control):
    @model_validator(mode="after")
    def validate_task22(self):
        if (
            self.study != NAMESPACE
            or self.seed != 2028
            or self.endpoint != 512
            or self.dev_milestones != (128, 256, 384)
            or self.main_mode != "shared"
            or self.reference_sha256 != REFERENCE_SHA256
            or not self.alignment_gate_hash
            or self.parent_marker_sha256 is not None
            or self.calibrated_ungated_scale is not None
        ):
            raise ValueError("Expected the 512-episode matched alignment replication")
        return self


def arm_for(method: str) -> str:
    return {"Control": "control", "Aprime": "A", "Initial": "control"}.get(method, method)


def control_for(method: str, seed: int, historical: dict) -> Task21Control:
    if method not in MATRIX.get(seed, ()):
        raise ValueError("Method and training seed are outside the frozen matrix")
    values = historical | {
        "study": NAMESPACE,
        "seed": seed,
        "calibrated_ungated_scale": A_PRIME if method == "Aprime" else None,
    }
    cls = ReplicationAlignmentControl if method in {"C", "D"} else Task21Control
    return cls.model_validate(values)


def config_class(method: str, study: str) -> type[Task21Control]:
    if study == CONTINUATION:
        return ContinuationControl
    if method in {"C", "D"}:
        return ReplicationAlignmentControl if study == NAMESPACE else Task22Control
    return Task21Control
