"""A portable shared-adapter study with a per-batch ungated norm match."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import cast

from selfplay_opsd.accelerated import BufferedPolicy, IndependentStreams, queued_worker
from selfplay_opsd.core import OracleSpec, TaskSpec, keyed_seed
from selfplay_opsd.mechanism import FLOOR
from selfplay_opsd.pdb_verifier import PdbEnvironment
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task19_rollout import Repair, privilege, repair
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
        self.match_rollouts(rolls)
        return rolls, teacher_seconds

    def match_rollouts(self, rolls: dict[str, list[Repair]]) -> None:
        started = time.monotonic()
        self._matched_gradients: dict[int, tuple[Grads, Grads, dict]] = {}
        gated_total, ungated_total = self.zeros(), self.zeros()
        for episodes in rolls.values():
            rl, gated, ungated, signals = self.components(episodes)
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

    def components(self, episodes: list[Repair]) -> tuple[Grads, Grads, Grads, dict]:
        rl, gated, gated_signals = super().student_gradient(episodes, gated=True, use_sd=True)
        _, ungated, signals = super().student_gradient(episodes, gated=False, use_sd=True)
        signals.update({key: gated_signals[key] for key in ("rl_loss", "ratio", "clipped")})
        return rl, gated, ungated, signals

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


class SharedGradientStudy(MatchedUngatedStudy):
    """Experimental runtime. Never load an online checkpoint as this identity."""

    recompute_auxiliary = False

    @property
    def identity(self) -> dict:
        return super().identity | {
            "gradient_engine": "recompute-aux-v1" if self.recompute_auxiliary else "shared-turn-v1"
        }

    def components(self, episodes: list[Repair]) -> tuple[Grads, Grads, Grads, dict]:
        if self.recompute_auxiliary:
            rl, gated, signals = self._student_gradient(episodes, gated=True, use_sd=True)
            _, ungated, aux = self._student_gradient(
                episodes, gated=False, use_sd=True, auxiliary_only=True
            )
            aux.update({key: signals[key] for key in ("rl_loss", "ratio", "clipped")})
            return rl, gated, ungated, aux
        gated = self.zeros()
        rl, ungated, signals = self._student_gradient(
            episodes, gated=False, use_sd=True, gated_out=gated
        )
        return rl, gated, ungated, signals


class IndependentRolloutStudy(SharedGradientStudy):
    """Experimental shared update with independent, memory-bounded student turns."""

    rollout_slots = 2
    rollout_bytes_per_token = 850_000

    @property
    def identity(self) -> dict:
        return super().identity | {
            "rollout_engine": "independent-cuda-streams",
            "rollout_slots": self.rollout_slots,
            "rollout_bytes_per_token": self.rollout_bytes_per_token,
        }

    def rollouts(self, tasks: dict, *, distill: bool) -> tuple[dict[str, list[Repair]], float]:
        if self.arm != "B" or self.mode != "shared" or not distill:
            raise ValueError("Independent rollouts require the shared difficulty proposer")
        if not isinstance(self.policy, BufferedPolicy):
            raise TypeError("Independent rollouts require a buffered policy")
        streamed = IndependentStreams(self.policy, self.rollout_bytes_per_token)
        requests = [
            (task_id, slot, task, oracle)
            for task_id, (task, oracle) in tasks.items()
            for slot in range(self.student_group_size)
        ]

        def attempt(request: tuple[str, int, TaskSpec, OracleSpec]) -> tuple[str, Repair]:
            task_id, slot, task, oracle = request
            seed = keyed_seed(self.cfg.seed, "student", self.iteration, task_id, slot)
            result = repair(
                cast(SharedPolicy, streamed),
                self.sandbox,
                self.cfg,
                task,
                oracle,
                seed,
                environment=PdbEnvironment,
            )
            return task_id, result

        rolls: dict[str, list[Repair]] = {task_id: [] for task_id in tasks}
        with queued_worker(self.sandbox):
            with ThreadPoolExecutor(max_workers=self.rollout_slots) as pool:
                for task_id, episode in pool.map(attempt, requests):
                    rolls[task_id].append(episode)
        self.peak_student_turns = streamed.peak_active_turns

        started = time.monotonic()
        for task_id, episodes in rolls.items():
            for episode in episodes:
                privilege(self.policy, self.cfg, tasks[task_id][1], episode)
        teacher_seconds = time.monotonic() - started
        self.match_rollouts(rolls)
        return rolls, teacher_seconds
