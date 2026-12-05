"""Exact-lineage continuation control for the optional longer horizon."""

from __future__ import annotations

from pydantic import Field, model_validator

from selfplay_opsd.task21 import Task21Control

NAMESPACE = "repair-selfplay-2026-task27-v1"
PARENT_STUDY = "repair-selfplay-2026-task21-pdb-prompt-v2"


class ContinuationControl(Task21Control):
    parent_marker_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def validate_study(self):
        if (
            self.study != NAMESPACE
            or self.seed not in {2026, 2027}
            or self.endpoint != 1024
            or self.dev_milestones != (640, 768, 896)
        ):
            raise ValueError("Continuation requires the frozen 1,024-attempt protocol")
        Task21Control.model_validate(
            self.model_dump(exclude={"parent_marker_sha256"})
            | {"study": PARENT_STUDY, "endpoint": 512, "dev_milestones": (128, 256, 384)}
        )
        return self
