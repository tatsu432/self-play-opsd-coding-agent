"""Measure realized utility after restored AdamW interventions on a disjoint probe."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import signal
import statistics
from collections import Counter
from pathlib import Path
from typing import cast

import torch
from refinement_replay import archived_candidates, checked_repairs, load_snapshot, restore_snapshot
from task23_experiment import stopped

from selfplay_opsd.core import TaskSpec, digest, keyed_seed, read_json
from selfplay_opsd.objectives import alignment
from selfplay_opsd.pdb_verifier import PdbEnvironment, PdbOracle, verify_pdb
from selfplay_opsd.policy import HFPolicy
from selfplay_opsd.refinement_evaluation import EvaluationRecords
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task19_policy import visibility
from selfplay_opsd.task19_protocol import STUDENT_TOOLS, render_call, student_history
from selfplay_opsd.task19_train import Grads, add_gradient, exact_reference, joint_step, norm
from selfplay_opsd.task21 import Task21Study
from selfplay_opsd.task22 import Reference, Task22Study, paired_rewards
from selfplay_opsd.task22_contract import REPLICATION
from selfplay_opsd.task25 import REFERENCE_TOKENS

ROOT = Path("/runs/repair-selfplay-2026-task28-v1")
COHORT = Path("/runs/repair-selfplay-2026-task26-v1/cohorts/complete.json")
CATEGORIES = ("all_failed", "mixed", "all_succeeded")


def category(candidate: dict) -> str:
    successes = sum(row["success"] for row in candidate["repairs"])
    return CATEGORIES[0] if not successes else CATEGORIES[2] if successes == 4 else CATEGORIES[1]


def freeze_candidates(study, state, record, historical, receipts) -> list[dict] | None:
    saved = receipts.get("candidate-pool")
    if saved is not None:
        return saved["rows"]
    pool = archived_candidates(historical, record)
    for round_index in range(6):
        if all(Counter(map(category, pool))[key] >= 4 for key in CATEGORIES) or len(pool) >= 32:
            break
        if stopped():
            return None
        key = f"round:{round_index}"
        selected = receipts.get(key)
        if selected is None:
            restore_snapshot(study, state, record)
            study.proposal_groups += 100_000 + 4 * round_index
            study.iteration += 100_000 + round_index
            study.seen.update(candidate["task"] for candidate in pool)
            _, tasks, _ = study.collect(4)
            selected = {
                task: {
                    "task": spec.model_dump(mode="json"),
                    "oracle": oracle.model_dump(mode="json"),
                }
                for task, (spec, oracle) in tasks.items()
                if task not in {row["task"] for row in pool}
            }
            receipts.write(key, selected)
        # Refills retain the frozen policy and use a distinct deterministic decode stream.
        study.iteration = record["iteration"] + 100_000 + round_index
        for task, item in selected.items():
            if stopped():
                return None
            receipt_key = f"candidate:{round_index}:{task}"
            candidate = receipts.get(receipt_key)
            if candidate is None:
                spec, oracle = (
                    TaskSpec.model_validate(item["task"]),
                    PdbOracle.model_validate(item["oracle"]),
                )
                rollouts, _ = study.rollouts({task: (spec, oracle)}, distill=True)
                candidate = {
                    "task": task,
                    "family": oracle.provenance["family_id"],
                    "origin": "frozen_on_policy",
                    "repairs": [row.model_dump(mode="json") for row in rollouts[task]],
                }
                receipts.write(receipt_key, candidate)
            pool.append(candidate)
    by_task = {row["task"]: row for row in pool}
    ordered = sorted(
        by_task.values(), key=lambda row: digest([28, record["snapshot"], row["task"]])
    )
    take = [row for key in CATEGORIES for row in [v for v in ordered if category(v) == key][:4]]
    receipts.write(
        "candidate-pool", {"rows": take, "available": dict(Counter(map(category, ordered)))}
    )
    return take


def tokenized_probe(study: Task21Study, rows: list[dict]) -> tuple[list[Reference], list[str]]:
    prepared, rejected = [], []
    for row in rows:
        task, oracle = TaskSpec.model_validate(row["task"]), PdbOracle.model_validate(row["oracle"])
        try:
            old, new = exact_reference(task.initial_source, oracle.correct_source)
            action = render_call(
                "replace_text", {"path": "src/solution.py", "old_text": old, "new_text": new}
            )
            env = PdbEnvironment(task, oracle, study.sandbox, cast(HFPolicy, study.policy))
            if env.replace_source(old, new) != oracle.correct_source:
                raise ValueError("Reference differs from the native edit")
            prompt = study.policy.encode(
                student_history(task, study.cfg.episode), STUDENT_TOOLS, True
            )
            targets = study.policy.tokenizer.encode(
                "</think>\n\n" + action, add_special_tokens=False
            )
            kinds, _ = visibility(targets, study.policy.markers, study.policy.eos, True)
            mask = [kind == "tool" for kind in kinds]
            limits = study.cfg.episode
            if (
                not any(mask)
                or len(targets) > limits.max_turn_generated_tokens
                or len(prompt) + len(targets) > limits.max_student_sequence_tokens
            ):
                raise ValueError("Probe action does not fit the native token masks")
            if not verify_pdb(study.sandbox, oracle.correct_source, task, oracle).passed:
                raise ValueError("Locked probe oracle no longer passes")
        except (ValueError, SyntaxError):
            rejected.append(task.task_id)
        else:
            prepared.append((prompt, targets, mask))
    return prepared, rejected


def historical_references(study: Task21Study) -> tuple[list[Reference], set[str]]:
    root = Path("/runs") / REPLICATION / "align-qualify-seed2026"
    gate, cache = root / "complete-align-qualify.json", root / "references.json"
    result, content = read_json(gate)["result"], read_json(cache)
    rows = [
        [row[key] for key in ("task_id", "prompt", "targets", "mask")] for row in content["rows"]
    ]
    checksum = hashlib.sha256(json.dumps(rows, separators=(",", ":")).encode()).hexdigest()
    if (
        not result["ready"]
        or file_hash(cache) != result["tokenized_sha256"]
        or checksum != REFERENCE_TOKENS
        or content["worker"] != study.sandbox.identity()
        or content["data"] != study.repository.hash
    ):
        raise ValueError("Alignment reference is outside the qualified historical identity")
    return Task22Study.tokenized(content), {row["family_id"] for row in content["rows"]}


def ce(study: Task21Study, refs: list[Reference]) -> list[float]:
    loss = []
    for prompt, targets, mask in refs:
        scores, _ = study.policy.score(prompt, targets, None, gradients=False)
        loss.append(float(-scores[torch.tensor(mask, device=scores.device)].mean()))
    return loss


def student_direction(study: Task21Study, candidate: dict) -> tuple[Grads, Grads]:
    repaired = checked_repairs(candidate["repairs"], candidate["task"])
    rl, sd, _ = study.student_gradient(repaired, gated=True, use_sd=True)
    return rl, sd


def apply_student(study: Task21Study, direction: Grads) -> dict:
    return joint_step(study.policy, direction, study.zeros(), 0.0, study.cfg.grad_clip)


def zero_adam(study: Task21Study) -> float:
    baseline = [value.detach().clone() for value in study.policy.parameters]
    for parameter in study.policy.parameters:
        parameter.grad = torch.zeros_like(parameter)
    study.policy.optimizer.step()
    study.policy.optimizer.zero_grad(set_to_none=True)
    return norm(
        [
            value.detach() - initial
            for value, initial in zip(study.policy.parameters, baseline, strict=True)
        ]
    )


def run_utility(output: Path, manifest: dict, receipts: EvaluationRecords) -> None:
    study, state, record, root = load_snapshot(manifest, output)
    refs, reference_families = historical_references(study)
    cohorts = read_json(COHORT)
    ce_rows = cohorts["cohorts"]["probe_ce"]
    probe_families = {row["oracle"]["provenance"]["family_id"] for row in ce_rows}
    historical_families = {
        oracle.provenance["family_id"]
        for split in study.repository.partition_names()
        for _, oracle in study.repository.tasks(split)
    }
    if probe_families & (reference_families | historical_families):
        raise ValueError("Probe overlaps a historical or reference family")
    cache = receipts.get("probe-tokens")
    if cache is None:
        probe, rejected = tokenized_probe(study, ce_rows)
        cache = {"tokens": probe, "rejected": rejected}
        receipts.write("probe-tokens", cache)
    probe = cache["tokens"]
    if len(probe) < 24:
        raise ValueError("Fewer than 24 independently verified native probe actions")
    candidates = freeze_candidates(study, state, record, root, receipts)
    if candidates is None:
        return
    if any(c["family"] in probe_families for c in candidates):
        raise ValueError("Candidate and diagnostic probe share a family")
    restore_snapshot(study, state, record)
    baseline = receipts.get("controls")
    if baseline is None:
        probe_base, reference_base = ce(study, probe), ce(study, refs)
        restore_snapshot(study, state, record)
        untouched = ce(study, probe)
        restore_snapshot(study, state, record)
        displacement = zero_adam(study)
        zero_ce = ce(study, probe)
        baseline = {
            "probe": probe_base,
            "reference": reference_base,
            "no_update_drift": statistics.mean(
                a - b for a, b in zip(probe_base, untouched, strict=True)
            ),
            "no_update_max_abs": max(
                abs(a - b) for a, b in zip(probe_base, untouched, strict=True)
            ),
            "zero_adam_utility": statistics.mean(
                a - b for a, b in zip(probe_base, zero_ce, strict=True)
            ),
            "zero_adam_displacement": displacement,
        }
        receipts.write("controls", baseline)
    restore_snapshot(study, state, record)
    reference = study.reference_gradient(refs)
    scale, _ = study.loss_scales()
    rows = []
    for candidate in candidates:
        if stopped():
            return
        key = f"utility:{candidate['task']}"
        outcome = receipts.get(key)
        if outcome is None:
            restore_snapshot(study, state, record)
            rl, sd = student_direction(study, candidate)
            hybrid = [a.add(b, alpha=scale) for a, b in zip(rl, sd, strict=True)]
            scores = paired_rewards(
                rl, sd, reference, scale, [row["success"] for row in candidate["repairs"]]
            )
            before = [p.detach().clone() for p in study.policy.parameters]
            step = apply_student(study, hybrid)
            displacement = [
                p.detach() - original
                for p, original in zip(study.policy.parameters, before, strict=True)
            ]
            independent = ce(study, probe)
            original_reference = ce(study, refs)
            outcome = {
                "task": candidate["task"],
                "family": candidate["family"],
                "origin": candidate["origin"],
                "category": category(candidate),
                "scores": scores,
                "update": step,
                "reference_displacement_cosine": alignment(
                    [-part for part in displacement], reference
                ).cosine,
                "utility_by_probe": [
                    a - b for a, b in zip(baseline["probe"], independent, strict=True)
                ],
                "utility": statistics.mean(
                    a - b for a, b in zip(baseline["probe"], independent, strict=True)
                ),
                "reference_utility": statistics.mean(
                    a - b for a, b in zip(baseline["reference"], original_reference, strict=True)
                ),
            }
            receipts.write(key, outcome)
        rows.append(outcome)
    atomic_json(
        output / "complete-utility.json",
        {
            "identity": manifest["identity"],
            "controls": baseline,
            "candidates": rows,
            "probe_count": len(probe),
            "probe_action_rejections": cache["rejected"],
            "category_coverage": dict(Counter(row["category"] for row in rows)),
        },
    )


def ranking_batches(rows: list[dict], snapshot: str) -> dict[str, list[str]]:
    batches: dict[str, list[str]] = {}
    for label in (
        "C-top",
        "D-top",
        "C-bottom",
        "D-bottom",
        "difficulty-top",
        "random",
        "untouched",
    ):
        batches[label] = []
        if label == "untouched":
            continue
        method = label.split("-", 1)[0]
        for stratum in CATEGORIES:
            group = [row for row in rows if row["category"] == stratum]
            if not group:
                raise ValueError("Verifier confirmation requires candidates in all categories")

            def sort_key(row, stratum=stratum, method=method, label=label):
                tie = digest([28, snapshot, stratum, row["task"]])
                score = (
                    0
                    if method == "random"
                    else row["scores"]["difficulty"]
                    if method == "difficulty"
                    else row["scores"][method]["reward"]
                )
                return (score if label.endswith("bottom") else -score, tie)

            batches[label].append(min(group, key=sort_key)["task"])
    return batches


def run_verifier(output: Path, manifest: dict, receipts: EvaluationRecords) -> None:
    study, state, record, _ = load_snapshot(manifest, output)
    if record["episodes"] != 384:
        raise ValueError("Verifier confirmation uses the two prespecified late snapshots")
    utility = read_json(output / "complete-utility.json")
    candidates = {row["task"]: row for row in receipts.get("candidate-pool")["rows"]}
    probe = read_json(COHORT)["cohorts"]["probe_verify"]
    if len(probe) != 16:
        raise ValueError("Verifier confirmation requires the independent 16-task panel")
    picks = ranking_batches(utility["candidates"], record["snapshot"])
    scale, _ = study.loss_scales()
    completed = {}
    for label, tasks in picks.items():
        if stopped():
            return
        restore_snapshot(study, state, record)
        if tasks:
            gradient = study.zeros()
            for task in tasks:
                rl, sd = student_direction(study, candidates[task])
                add_gradient(
                    gradient,
                    [a.add(b, alpha=scale) for a, b in zip(rl, sd, strict=True)],
                    1 / len(tasks),
                )
            apply_student(study, gradient)
        values = []
        for row in probe:
            if stopped():
                return
            task, oracle = (
                TaskSpec.model_validate(row["task"]),
                PdbOracle.model_validate(row["oracle"]),
            )
            key = f"verified:{digest(tasks)}:{task.task_id}"
            value = receipts.get(key)
            if value is None:
                rollout = study.repair_episode(
                    task, oracle, keyed_seed(28001, "utility-verifier", task.task_id)
                )
                value = {
                    "task": task.task_id,
                    "family": oracle.provenance["family_id"],
                    **rollout.metrics(),
                }
                receipts.write(key, value)
            values.append(value)
        completed[label] = values
    atomic_json(
        output / "complete-verifier.json",
        {"identity": manifest["identity"], "selection": picks, "rows": completed},
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("utility", "verify-utility"), required=True)
    args = parser.parse_args()
    if (
        args.output.parent != ROOT
        or not os.getenv("SLURM_JOB_ID")
        or not os.getenv("SELFPLAY_WORKER_TOKEN")
        or os.getenv("SELFPLAY_ALLOCATED_GPU_COUNT") != "1"
    ):
        raise RuntimeError("Task 28 requires the guarded Yale GPU worker")
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: None)
    signal.signal(signal.SIGUSR1, lambda *_: None)
    manifest = read_json(args.output / "manifest.json")
    if (
        digest(manifest["identity"]) != manifest["identity_sha256"]
        or file_hash(COHORT) != manifest["identity"]["cohort_sha256"]
    ):
        raise ValueError("Utility or probe identity differs")
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records = EvaluationRecords(args.output / "records.sqlite")
        try:
            (run_utility if args.stage == "utility" else run_verifier)(
                args.output, manifest, records
            )
        finally:
            records.close()


if __name__ == "__main__":
    main()
