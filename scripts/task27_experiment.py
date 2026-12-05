"""Run restored gating diagnostics or the exact-lineage extended training horizon."""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
from pathlib import Path

import torch
from refinement_replay import archived_candidates, checked_repairs, load_snapshot, restore_snapshot
from task21_experiment import run_study
from task23_experiment import stopped
from task28_experiment import apply_student, category

from selfplay_opsd.core import digest, keyed_seed, read_json
from selfplay_opsd.objectives import alignment
from selfplay_opsd.refinement_evaluation import EvaluationRecords
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
from selfplay_opsd.task19_policy import STUDENT_SAMPLING
from selfplay_opsd.task19_train import norm
from selfplay_opsd.task21 import Task21Study
from selfplay_opsd.task25 import A_PRIME, RUNTIME_KEYS, arm_for, config_class
from selfplay_opsd.task27 import NAMESPACE, ContinuationControl

ROOT = Path("/runs") / NAMESPACE
FLOOR = 1e-12


def scale_to(gate_norm: float, other_norm: float) -> tuple[float, str]:
    if other_norm <= FLOOR:
        return 0.0, "source_near_zero"
    if gate_norm <= FLOOR:
        return 0.0, "target_near_zero"
    ratio = gate_norm / other_norm
    return min(ratio, 100.0), "bounded" if ratio > 100.0 else "matched"


def shuffled_aux(study, repairs, seed: int) -> list[torch.Tensor]:
    gradient = study.zeros()
    rng = torch.Generator(device="cpu").manual_seed(seed)
    token_scale = 1 / (study.student_group_size * study.cfg.episode.max_generated_tokens)
    for repair in repairs:
        for turn in repair.turns:
            if not turn.ids:
                continue
            _, raw = study.policy.score(
                turn.prompt,
                turn.ids,
                STUDENT_SAMPLING,
                gradients=True,
                exact_prefix=not study.cfg.cached_rollout,
                raw_also=True,
            )
            if raw is None or turn.teacher_logps is None or turn.frozen_student_logps is None:
                raise ValueError("Shuffled diagnostic requires sampled FP32 OPSD scores")
            gap = raw.new_tensor(turn.teacher_logps) - raw.new_tensor(turn.frozen_student_logps)
            gate = gap.sigmoid().detach()
            permutation = torch.randperm(len(gate), generator=rng).to(gate.device)
            loss = -(raw * gap.clamp(-5, 5).detach() * gate[permutation]).sum() * token_scale
            study.accumulate(gradient, loss)
    return gradient


def token_summary(repairs) -> list[dict]:
    bins: dict[tuple[str, str, str], list[float]] = {}
    for repair in repairs:
        length = sum(len(turn.ids) for turn in repair.turns)
        index = 0
        for turn in repair.turns:
            for teacher, student, kind in zip(
                turn.teacher_logps or [],
                turn.frozen_student_logps or [],
                turn.token_kinds,
                strict=True,
            ):
                gap = teacher - student
                label = (
                    "early" if 2 * index < length else "late",
                    kind,
                    "positive" if gap >= 0 else "negative",
                )
                bins.setdefault(label, []).append(gap)
                index += 1
    return [
        {"position": position, "token_kind": kind, "gap_sign": sign, "gaps": values}
        for (position, kind, sign), values in sorted(bins.items())
    ]


def diagnostics(output: Path, manifest: dict) -> None:
    study, state, record, historical = load_snapshot(manifest, output)
    candidates = archived_candidates(historical, record)
    if not candidates:
        raise ValueError("No verified replay batch follows this archived snapshot")
    nominal, _ = study.loss_scales()
    data = EvaluationRecords(output / "records.sqlite")
    results = []
    try:
        for candidate in sorted(candidates, key=lambda row: digest([27, row["task"]])):
            if stopped():
                return
            task = candidate["task"]
            prior = data.get(task)
            if prior is not None:
                results.append(prior)
                continue
            restore_snapshot(study, state, record)
            repairs = checked_repairs(candidate["repairs"], task)
            rl, gated, signals = study.student_gradient(repairs, gated=True, use_sd=True)
            _, ungated, _ = study.student_gradient(repairs, gated=False, use_sd=True)
            shuffled = shuffled_aux(study, repairs, keyed_seed(27001, record["snapshot"], task))
            gu, shuffle = (
                scale_to(norm(gated), norm(ungated)),
                scale_to(norm(gated), norm(shuffled)),
            )
            variants = (
                ("gated", gated, nominal, "reference"),
                ("ungated", ungated, nominal, "nominal"),
                ("fixed_attenuation", ungated, A_PRIME, "fixed"),
                ("norm_matched", ungated, nominal * gu[0], gu[1]),
                ("norm_controlled_shuffle", shuffled, nominal * shuffle[0], shuffle[1]),
            )
            outcome = {
                "category": category(candidate),
                "family": candidate["family"],
                "raw_gated_ungated_cosine": alignment(gated, ungated).cosine,
                "gate_weights": signals["gate"],
                "tokens": token_summary(repairs),
                "variants": [],
            }
            gated_displacement = None
            for name, aux, coefficient, norm_match in variants:
                restore_snapshot(study, state, record)
                weighted = [grad * coefficient for grad in aux]
                direction = [a + b for a, b in zip(rl, weighted, strict=True)]
                before = [p.detach().clone() for p in study.policy.parameters]
                step = apply_student(study, direction)
                delta = [
                    p.detach() - old for p, old in zip(study.policy.parameters, before, strict=True)
                ]
                if gated_displacement is None:
                    gated_displacement = delta
                rl_norm = norm(rl)
                outcome["variants"].append(
                    {
                        "variant": name,
                        "coefficient": coefficient,
                        "norm_matching": norm_match,
                        "auxiliary_norm": norm(weighted),
                        "auxiliary_to_rl": norm(weighted) / rl_norm if rl_norm > FLOOR else None,
                        "rl_auxiliary_cosine": alignment(rl, weighted).cosine,
                        "optimizer_cosine_to_gating": alignment(gated_displacement, delta).cosine,
                        **step,
                    }
                )
            data.write(task, outcome)
            results.append(outcome)
    finally:
        data.close()
    atomic_json(output / "complete-gates.json", {"identity": manifest["identity"], "rows": results})


def continue_run(output: Path, manifest: dict) -> None:
    identity = manifest["identity"]
    parent = identity["checkpoint_identity"]
    method = manifest["method"]
    parent_control = Path("/workspace") / manifest["parent_control"]
    if file_hash(parent_control) != identity["control_sha256"]:
        raise ValueError("Continuation control differs from the archived parent")
    base = config_class(method, parent["study"]).read(parent_control)
    if (
        base.science != parent["science"]
        or base.endpoint != 512
        or parent["arm"] != arm_for(method)
    ):
        raise ValueError("Parent is outside the matched 512-episode study")
    cfg = ContinuationControl.model_validate(
        base.model_dump()
        | {
            "study": NAMESPACE,
            "endpoint": 1024,
            "dev_milestones": [640, 768, 896],
            "parent_marker_sha256": identity["parent_marker_sha256"],
        }
    )
    payload = cfg.model_dump(mode="json")
    frozen = output / "control.json"
    if frozen.is_file() and read_json(frozen) != payload:
        raise ValueError("Long-horizon control changed between allocations")
    atomic_json(frozen, payload)

    def initialize(study: Task21Study) -> None:
        if (study.checkpoints.root / "latest.json").is_file():
            return
        checkpoint = Path("/runs") / identity["checkpoint_relative"]
        marker = checkpoint.parent.parent / "complete-main.json"
        if (
            file_hash(marker) != cfg.parent_marker_sha256
            or file_hash(checkpoint / "complete.json") != identity["checkpoint_sha256"]
        ):
            raise ValueError("Continuation parent or checkpoint marker changed")
        state, record = CheckpointManager.load(checkpoint)
        if (
            record["identity"] != parent
            or record["episodes"] != 512
            or parent["initial"] != study.initial
            or parent["data"] != study.repository.hash
            or parent["worker"] != study.sandbox.identity()
            or any(parent["execution"][key] != study.execution[key] for key in RUNTIME_KEYS)
            or not state["policy"]["optimizer"]["state"]
        ):
            raise ValueError("Continuation requires the archived optimizer, runtime, and lineage")
        restore_snapshot(study, state, record)
        study.protected = {study.iteration}
        study.empty_batches = state["empty_batches"]
        study.effective_updates = record["metrics"]["learning"]["effective_rl_updates"]
        atomic_json(
            output / "parent-checkpoint.json",
            {
                "identity": parent,
                "checkpoint": checkpoint.name,
                "snapshot": study.snapshot,
                "checkpoint_sha256": identity["checkpoint_sha256"],
                "episodes": 512,
            },
        )
        study.commit(
            {
                "learning": {"effective_rl_updates": study.effective_updates},
                "student_tokens": study.tokens,
            },
            None,
        )

    os.environ.update(SELFPLAY_WANDB_METHOD=method, SELFPLAY_WANDB_JOB_TYPE="continuation")
    run_study(
        argparse.Namespace(
            operation="main",
            arm=arm_for(method),
            output=output,
            expected_initial=None,
            resume=None,
            checkpoint_iteration=None,
            evaluation_exposure=1024,
        ),
        cfg,
        Task21Study,
        initialize=initialize,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("gates", "train", "eval", "offline"), required=True)
    args = parser.parse_args()
    if (
        args.output.parent != ROOT
        or not os.getenv("SLURM_JOB_ID")
        or not os.getenv("SELFPLAY_WORKER_TOKEN")
    ):
        raise RuntimeError("Task 27 requires the guarded Yale worker")
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: None)
    signal.signal(signal.SIGUSR1, lambda *_: None)
    manifest = read_json(args.output / "manifest.json")
    if digest(manifest["identity"]) != manifest["identity_sha256"]:
        raise ValueError("Task 27 manifest identity differs")
    with (args.output / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.stage == "gates":
            diagnostics(args.output, manifest)
        elif args.stage == "train":
            continue_run(args.output, manifest)
        else:
            from task25_evaluate import evaluate

            evaluate(args.output, offline=args.stage == "offline")


if __name__ == "__main__":
    main()
