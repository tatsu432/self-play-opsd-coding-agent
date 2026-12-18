"""Paired counterfactuals for a single archived shared-optimizer batch."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

import torch

from selfplay_opsd.objectives import alignment
from selfplay_opsd.storage import restore_rng, rng_state
from selfplay_opsd.task19_train import Grads, joint_step, norm
from selfplay_opsd.task25 import A_PRIME

FLOOR = 1e-12
NOMINAL = 0.1717172194518303
PROPOSER = 0.30352814071666645


def plus(a: Grads, b: Grads, k: float = 1) -> Grads:
    return [x.add(y, alpha=k) for x, y in zip(a, b, strict=True)]


def scale(a: Grads, k: float) -> Grads:
    return [x * k for x in a]


def ratio(a: float, b: float) -> float | None:
    return a / b if b > FLOOR else None


def describe(
    v: Grads, reference: Grads, gated: Grads | None = None, *, displacement: bool = False
) -> dict:
    score = alignment(v, reference)
    cosine = score.cosine
    result = {
        "norm": score.candidate_norm,
        "near_zero": score.candidate_norm <= FLOOR,
        "reference_alignment": -cosine if displacement and cosine is not None else cosine,
    }
    if gated is not None:
        pair = alignment(v, gated)
        result.update(
            cosine_to_GG=pair.cosine,
            relative_difference=ratio(norm(plus(v, gated, -1)), pair.reference_norm),
        )
    return result


@dataclass
class Batch:
    rl: Grads
    proposer: Grads
    gated: Grads
    ungated: Grads
    reference: Grads
    shuffled: tuple[Grads, ...] = ()
    rlsd: Grads | None = None
    gated_by_success: dict[int, Grads] | None = None

    def variants(self) -> Iterator[tuple[str, Grads, float | None]]:
        yield "GG", self.gated, NOMINAL
        yield "UU", self.ungated, NOMINAL
        yield "fixed", self.ungated, A_PRIME
        ng, nu = norm(self.gated), norm(self.ungated)
        for name, vector, target in [("UG", self.ungated, ng), ("GU", self.gated, nu)] + [
            (f"shuffle{i}", v, ng) for i, v in enumerate(self.shuffled)
        ]:
            match = ratio(target, norm(vector))
            yield name, vector, None if match is None or target <= FLOOR else NOMINAL * match


def step(
    policy: Any,
    student: Grads,
    proposer: Grads,
    alpha: float,
    clip: float,
    *,
    explicit_zero: bool = False,
) -> tuple[dict, dict[str, Grads]]:
    """Use the trainer itself. A pre-step hook observes the already clipped gradient."""
    before = [p.detach().clone() for p in policy.parameters]
    combined = plus(student, proposer, alpha)
    clipped: Grads = []

    def capture(*args: Any) -> None:
        clipped.extend(p.grad.detach().clone() for p in policy.parameters)

    hook = policy.optimizer.register_step_pre_hook(capture)
    try:
        metrics = joint_step(policy, student, proposer, alpha, clip)
        if explicit_zero:
            if metrics["optimizer_step"]:
                raise ValueError("Explicit momentum diagnostic needs zero input")
            for p in policy.parameters:
                p.grad = torch.zeros_like(p)
            policy.optimizer.step()
            policy.optimizer.zero_grad(set_to_none=True)
            metrics["optimizer_step"] = True
        delta = [p.detach() - q for p, q in zip(policy.parameters, before, strict=True)]
        metrics["update_norm"] = norm(delta)
        return metrics, {"combined": combined, "clipped": clipped or combined, "full": delta}
    finally:
        hook.remove()


def replay(
    policy: Any,
    batch: Batch,
    clip: float,
    measure: Callable[[], dict[str, Any]] | None = None,
    *,
    verify: Callable[[str, bool, bool], list[dict[str, Any]]] | None = None,
) -> list[dict]:
    """All branches share one starting point. Restore even on a probe failure."""
    if any(p.grad is not None for p in policy.parameters):
        raise ValueError("Replay requires a clean gradient boundary")
    saved = deepcopy(policy.state())
    rng = rng_state()
    zero = scale(batch.rl, 0)
    rows = []

    def reset(fresh: bool):
        policy.restore(deepcopy(saved))
        if fresh:
            policy.optimizer.state.clear()
        restore_rng(rng)

    try:
        for fresh in (False, True):
            for proposer in (True, False):
                alpha = PROPOSER if proposer else 0.0
                reset(fresh)
                _, base = step(policy, batch.rl, batch.proposer, alpha, clip)
                baseline = base["full"]
                gg: dict[str, Grads] = {}
                variants = [*batch.variants(), ("baseline", zero, 0.0), ("zero_adam", zero, 0.0)]
                if batch.rlsd is not None:
                    variants.append(("RLSD", plus(batch.rlsd, batch.rl, -1), 1.0))
                if not fresh and proposer and batch.gated_by_success:
                    for successes, contribution in sorted(batch.gated_by_success.items()):
                        variants.append(
                            (f"omit_{successes}", plus(batch.gated, contribution, -1), NOMINAL)
                        )
                for name, aux, k in variants:
                    row: dict = {
                        "variant": name,
                        "fresh": fresh,
                        "proposer": proposer,
                        "coefficient": k,
                    }
                    rows.append(row)
                    if k is None:
                        row.update(status="undefined_match", raw_norm=norm(aux))
                        continue
                    reset(fresh)
                    explicit = name == "zero_adam"
                    student = zero if explicit else plus(batch.rl, aux, k)
                    if name == "RLSD" and batch.rlsd is not None:
                        student = batch.rlsd
                    metrics, vectors = step(
                        policy,
                        student,
                        batch.proposer,
                        0 if explicit else alpha,
                        clip,
                        explicit_zero=explicit,
                    )
                    if not explicit:
                        vectors.update(
                            raw=aux,
                            weighted=scale(aux, k),
                            marginal=plus(vectors["full"], baseline, -1),
                        )
                        denominator = norm(base["combined"]) + norm(vectors["weighted"])
                        fraction = ratio(norm(vectors["combined"]), denominator)
                        row["cancellation"] = None if fraction is None else 1 - fraction
                    if name == "GG":
                        gg = vectors
                    row.update(
                        status="ok",
                        step=metrics,
                        vectors={
                            key: describe(
                                value,
                                batch.reference,
                                gg[key],
                                displacement=key in ("full", "marginal"),
                            )
                            for key, value in vectors.items()
                        },
                    )
                    verified_rollouts = verify(name, fresh, proposer) if verify else None
                    if measure is not None:
                        row["probe"] = measure()
                    if verified_rollouts is not None:
                        row.setdefault("probe", {})["verified_rollouts"] = verified_rollouts
    finally:
        reset(False)
    return rows


def decompose(batch: Batch) -> dict:
    g, u = batch.gated, batch.ungated
    score = alignment(g, u)
    coefficient = None
    projection = None
    if score.reference_norm > FLOOR:
        dot = sum(float((x.double() * y.double()).sum()) for x, y in zip(g, u, strict=True))
        coefficient = dot / score.reference_norm**2
        residual = plus(g, u, -coefficient)
        energy = ratio(norm(residual), score.candidate_norm)
        projection = describe(residual, batch.reference) | {
            "energy_fraction": None if energy is None else energy**2
        }
    return {
        "gated_ungated_cosine": score.cosine,
        "coefficient": coefficient,
        "residual": projection,
        "nonlinear": describe(plus(g, u, -0.5), batch.reference),
    }


def factorial(values: dict[str, float]) -> dict[str, float] | None:
    if not {"UU", "UG", "GU", "GG"} <= values.keys():
        return None
    uu, ug, gu, gg = (values[k] for k in ("UU", "UG", "GU", "GG"))
    return {
        "direction": ((gu - uu) + (gg - ug)) / 2,
        "magnitude": ((ug - uu) + (gg - gu)) / 2,
        "interaction": gg - gu - ug + uu,
    }


def shuffled_signal(gap: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    gate = gap.detach().sigmoid()
    order = torch.randperm(gate.numel(), generator=generator).to(gate.device)
    return gap.detach().clamp(-5, 5) * gate[order]


def rlsd_advantage(advantage: float, gap: torch.Tensor, completed: int) -> torch.Tensor:
    """Algorithm 1. Clip log evidence before exponentiation to avoid overflow."""
    import math

    if completed < 0 or not math.isfinite(advantage):
        raise ValueError("Invalid RLSD schedule or advantage")
    mix = 0.5 * max(0.0, 1 - completed / 50)
    if advantage == 0 or mix == 0:
        return torch.full_like(gap, advantage)
    signed = gap.detach() * (1 if advantage > 0 else -1)
    weight = signed.clamp(math.log(0.8), math.log(1.2)).exp()
    return advantage * ((1 - mix) + mix * weight)
