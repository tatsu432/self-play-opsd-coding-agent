"""A portable shared-adapter study with a per-batch ungated norm match."""

from __future__ import annotations

import math
import time

from selfplay_opsd.mechanism import FLOOR
from selfplay_opsd.task19_rollout import Repair
from selfplay_opsd.task19_train import Grads, add_gradient, norm
from selfplay_opsd.task21 import Task21Study


class MatchedUngatedStudy(Task21Study):
    """Keep difficulty rewards and match the gated auxiliary norm before joint clipping."""

    @property
    def identity(self) -> dict:
        return super().identity | {"student_objective": "batch_norm_matched_ungated"}

    def rollouts(self, tasks: dict, *, distill: bool) -> tuple[dict[str, list[Repair]], float]:
        if self.arm != "B" or self.mode != "shared" or not distill:
            raise ValueError("Dynamic norm matching requires the shared difficulty proposer")
        rolls, teacher_seconds = super().rollouts(tasks, distill=True)
        started = time.monotonic()
        self._matched_gradients: dict[int, tuple[Grads, Grads, dict]] = {}
        gated_total, ungated_total = self.zeros(), self.zeros()
        for episodes in rolls.values():
            rl, gated, gated_signals = super().student_gradient(episodes, gated=True, use_sd=True)
            _, ungated, signals = super().student_gradient(episodes, gated=False, use_sd=True)
            signals.update({key: gated_signals[key] for key in ("rl_loss", "ratio", "clipped")})
            add_gradient(gated_total, gated, 1 / len(rolls))
            add_gradient(ungated_total, ungated, 1 / len(rolls))
            self._matched_gradients[id(episodes)] = (rl, ungated, signals)
        gated_norm, ungated_norm = norm(gated_total), norm(ungated_total)
        if not (math.isfinite(gated_norm) and math.isfinite(ungated_norm)):
            raise FloatingPointError("Nonfinite auxiliary gradient in dynamic norm matching")
        scale = gated_norm / ungated_norm if ungated_norm > FLOOR else None
        self._norm_match = {
            "gated_norm": gated_norm,
            "ungated_norm": ungated_norm,
            "scale": scale,
            "undefined": scale is None and gated_norm > FLOOR,
            "backward_seconds": time.monotonic() - started,
        }
        return rolls, teacher_seconds

    def loss_scales(self) -> tuple[float, float]:
        strength, proposer = super().loss_scales()
        return strength * (self._norm_match["scale"] or 0.0), proposer

    def student_gradient(
        self, rolls: list[Repair], *, gated: bool, use_sd: bool
    ) -> tuple[Grads, Grads, dict]:
        return self._matched_gradients.pop(id(rolls))

    def update_diagnostics(
        self, rl: Grads, sd: Grads, proposer: Grads, rolls: dict[str, list[Repair]], signals: list
    ) -> dict:
        return {"dynamic_norm_match": self._norm_match | {"coefficient": self.loss_scales()[0]}}
