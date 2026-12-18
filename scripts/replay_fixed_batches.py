"""Continue one objective on a checksum-pinned sequence of archived batches."""

from __future__ import annotations

import math
from pathlib import Path
from statistics import mean

from selfplay_opsd.core import digest, read_json
from selfplay_opsd.mechanism import FLOOR, NOMINAL, PROPOSER, plus
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash, restore_rng, rng_state
from selfplay_opsd.task19_train import add_gradient, joint_step, norm

ARMS = ("baseline", "GG", "UG")


def fixed_inputs(root: Path, source: dict, record: dict, plan_path: Path, checksum: str):
    if file_hash(plan_path) != checksum:
        raise ValueError("The fixed-data plan is not pinned")
    plan = read_json(plan_path)
    steps = plan["batches"]
    if (
        plan["version"] != 1
        or plan["anchor"] != source["identity_sha256"]
        or plan["arm"] not in ARMS
        or len(steps) not in (4, 16)
    ):
        raise ValueError("Expected one objective and a four- or sixteen-batch sequence")
    identity = record["identity"]
    default = f"runs/{identity['study']}/{source['method']}-seed{source['seed']}"
    history = (root / source.get("history", default)).resolve(strict=True)
    episodes = record["episodes"]
    paths = []
    for offset, item in enumerate(steps, start=1):
        number = record["iteration"] + offset
        name = f"{number:06d}.json"
        meta = (history / "iterations" / name).resolve(strict=True)
        batch = (history / "batches" / name).resolve(strict=True)
        if any(not path.is_relative_to(root.resolve()) for path in (meta, batch)):
            raise ValueError("Fixed-data input is outside the recovery tree")
        if file_hash(meta) != item["iteration_sha256"] or file_hash(batch) != item["batch_sha256"]:
            raise ValueError("Fixed-data batch or iteration checksum differs")
        observed = read_json(meta)
        repair = read_json(batch)
        if (
            number != item["iteration"]
            or observed["iteration"] != number
            or observed["identity"] != identity
            or observed["batch"]["path"] != name
            or observed["batch"]["sha256"] != item["batch_sha256"]
            or observed["episodes"] - episodes != 4 * len(repair["repairs"])
            or (offset == 1 and repair["policy"] != record["snapshot"])
        ):
            raise ValueError("Fixed-data sequence changed run, order, or exposure")
        episodes = observed["episodes"]
        paths.append(batch)
    return plan, paths


def advance(study, groups, repairs, arm: str):
    rl, gated, ungated = study.zeros(), study.zeros(), study.zeros()
    ratios = []
    clipped = 0
    for group in repairs:
        local_rl, local_gated, signals = study.student_gradient(
            group, gated=True, use_sd=arm != "baseline"
        )
        add_gradient(rl, local_rl, 1 / len(repairs))
        add_gradient(gated, local_gated, 1 / len(repairs))
        ratios.extend(signals["ratio"])
        clipped += signals["clipped"]
        if arm == "UG":
            _, local_ungated, _ = study.student_gradient(group, gated=False, use_sd=True)
            add_gradient(ungated, local_ungated, 1 / len(repairs))
    if any(not math.isfinite(value) or value < 0 for value in ratios):
        raise FloatingPointError("Invalid behavior-policy ratio on a fixed-data branch")

    coefficient = NOMINAL if arm == "GG" else 0.0
    aux = gated
    if arm == "UG":
        gated_norm, ungated_norm = norm(gated), norm(ungated)
        if min(gated_norm, ungated_norm) <= FLOOR:
            raise ValueError("Dynamic norm matching is undefined for this archived batch")
        coefficient = NOMINAL * gated_norm / ungated_norm
        aux = ungated
    proposer, _ = study.proposer_gradient(groups)
    step = joint_step(
        study.policy, plus(rl, aux, coefficient), proposer, PROPOSER, study.cfg.grad_clip
    )
    supported = [value for value in ratios if value > 0]
    return {
        "step": step,
        "coefficient": coefficient,
        "active_student_ratio_count": len(ratios),
        "ratio_min": min(ratios, default=None),
        "ratio_max": max(ratios, default=None),
        "mean_negative_log_ratio_on_support": mean(-math.log(v) for v in supported)
        if supported
        else None,
        "support_exits": len(ratios) - len(supported),
        "clipped_ratio_count": clipped,
    }


def continue_batches(
    study,
    plan,
    paths,
    frozen,
    output,
    measure,
    verify,
    split_groups,
    *,
    stop_after=None,
    resume=None,
    resume_sha256=None,
):
    """Save cursor, adapter, optimizer and RNG state at the replay boundaries."""
    identity = digest(frozen)
    arm = plan["arm"]
    end = stop_after or len(paths)
    if end not in (4, 8, 12, 16) or end > len(paths):
        raise ValueError("A fixed-data segment must end on an available four-batch boundary")

    def measure_boundary():
        state = rng_state()
        try:
            return measure() | {"verified_rollouts": verify(arm, False, True)}
        finally:
            restore_rng(state)

    start = 0
    records = []
    milestones = {"0": measure_boundary()} if not resume else {}
    if resume:
        if file_hash(resume / "complete.json") != resume_sha256:
            raise ValueError("The continuation checkpoint is not pinned")
        state, metadata = CheckpointManager.load(resume)
        start, records, milestones = (
            metadata["completed_batches"],
            state["records"],
            state["milestones"],
        )
        if (
            metadata["identity"] != identity
            or start not in (4, 8, 12)
            or start >= end
            or len(records) != start
        ):
            raise ValueError("Continuation checkpoint does not match the intended sequence segment")
        study.policy.restore(state["policy"])
        restore_rng(state["rng"])
        if study.policy.version() != metadata["snapshot"]:
            raise ValueError("The continuation adapter did not restore exactly")

    checkpoints = CheckpointManager(output)
    for cursor in range(start + 1, end + 1):
        path = paths[cursor - 1]
        if file_hash(path) != plan["batches"][cursor - 1]["batch_sha256"]:
            raise ValueError("Archived batch changed during the fixed-data replay")
        archived = read_json(path)
        groups, repairs = split_groups(archived)
        observations = advance(study, groups, repairs, arm)
        records.append(
            {
                "cursor": cursor,
                "policy_denominator": archived["policy"],
                "archived_attempts": sum(len(group) for group in repairs),
            }
            | observations
        )
        if cursor in (4, len(paths)):
            milestones[str(cursor)] = measure_boundary()
        if cursor % 4 == 0:
            checkpoints.save(
                cursor,
                {
                    "policy": study.policy.state(),
                    "rng": rng_state(),
                    "records": records,
                    "milestones": milestones,
                },
                {
                    "identity": identity,
                    "completed_batches": cursor,
                    "snapshot": study.policy.version(),
                },
            )
        print(f"Completed frozen batch {cursor}/{end} for {arm}", flush=True)
    atomic_json(
        output / "diagnostics.json",
        {
            "identity": identity,
            "arm": arm,
            "completed_batches": end,
            "batches": records,
            "milestones": milestones,
        },
    )
