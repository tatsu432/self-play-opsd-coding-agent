"""Replay an archived optimizer batch and optionally evaluate frozen repair probes."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path
from statistics import mean

import torch
from refinement_replay import checked_repairs, restore_snapshot
from replay_fixed_batches import continue_batches, fixed_inputs
from task19_experiment import execution_identity
from task23_experiment import check_canary
from task28_experiment import ce, tokenized_probe

from selfplay_opsd.core import TaskSpec, digest, keyed_seed, read_json
from selfplay_opsd.functional import divergence, selected_states
from selfplay_opsd.mechanism import (
    NOMINAL,
    PROPOSER,
    Batch,
    decompose,
    factorial,
    replay,
    rlsd_advantage,
    shuffled_signal,
)
from selfplay_opsd.pdb_verifier import PdbOracle
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
from selfplay_opsd.task19 import centered_rewards, clipped_sum
from selfplay_opsd.task19_policy import STUDENT_SAMPLING, SharedPolicy
from selfplay_opsd.task19_rollout import Proposal
from selfplay_opsd.task19_train import add_gradient
from selfplay_opsd.task21 import PdbRepository, Task21Study
from selfplay_opsd.task22 import Task22Study
from selfplay_opsd.task25 import REFERENCE_TOKENS, RUNTIME_KEYS, arm_for, config_class


def restored_path(root: Path, name: str) -> Path:
    path = (root / name).resolve(strict=True)
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Source outside restoration root")
    return path


def verified_snapshot(root: Path, manifest: dict):
    info = manifest["identity"]
    expected = info["checkpoint_identity"]
    method = manifest["method"]
    seed = info["seed"]
    if (
        digest(info) != manifest["identity_sha256"]
        or expected["arm"] != arm_for(method)
        or method not in ("Control", "A", "Aprime", "B", "C", "D")
        or seed not in range(2026, 2030)
        or seed != manifest["seed"]
    ):
        raise ValueError("Unrecognized snapshot")

    control = restored_path(root, manifest["control"])
    cfg = config_class(method, expected["study"]).read(control)
    if (
        file_hash(control) != info["control_sha256"]
        or cfg.science != expected["science"]
        or cfg.seed != seed
        or cfg.sd_scale != NOMINAL
        or cfg.proposer_scale != PROPOSER
    ):
        raise ValueError("Wrong control")
    folder = manifest.get("history", f"runs/{expected['study']}/{method}-seed{seed}")
    i = info["iteration"]
    cp = restored_path(root, f"{folder}/checkpoints/{i:06d}")
    if (
        file_hash(cp / "complete.json") != info["checkpoint_sha256"]
        or not {"state.pt", "metadata.json"} <= read_json(cp / "complete.json")["files"].keys()
    ):
        raise ValueError("Checkpoint is not pinned")
    state, record = CheckpointManager.load(cp)
    if (
        record["identity"] != expected
        or record["iteration"] != i
        or record["episodes"] != info["exposure"]
        or not state["policy"]["optimizer"]["state"]
    ):
        raise ValueError("Incompatible historical state")
    return cfg, state, record, folder


def verified_inputs(root: Path, manifest: dict):
    cfg, state, record, folder = verified_snapshot(root, manifest)
    i, expected = record["iteration"], record["identity"]
    successor = restored_path(root, f"{folder}/iterations/{i + 1:06d}.json")
    after = read_json(successor)
    if after["iteration"] != i + 1 or after["identity"] != expected:
        raise ValueError("Wrong successor")
    target = restored_path(root, f"{folder}/batches/{i + 1:06d}.json")
    if after["batch"]["path"] != target.name or file_hash(target) != after["batch"]["sha256"]:
        raise ValueError("Unverified batch")
    batch = read_json(target)
    if batch["policy"] != record["snapshot"] or after["episodes"] - record["episodes"] != 4 * len(
        batch["repairs"]
    ):
        raise ValueError("Wrong behavior snapshot or exposure")
    return cfg, state, record, after, batch


def complete_groups(batch):
    groups = [[Proposal.model_validate(x) for x in rows] for rows in batch["proposals"]]
    tasks = dict.fromkeys(p.task for group in groups for p in group if p.task)
    if not tasks or tasks.keys() != batch["repairs"].keys() or any(len(g) != 4 for g in groups):
        raise ValueError("Incomplete historical group")
    return groups, [checked_repairs(batch["repairs"][key], key) for key in tasks]


def extra_gradients(study, rolls):
    outputs = [study.zeros() for _ in range(5)]
    rlsd = study.zeros()
    steps = {int(s["step"]) for s in study.policy.optimizer.state.values()}
    if len(steps) != 1:
        raise ValueError("Missing or inconsistent AdamW step")
    completed = steps.pop()
    generators = [
        torch.Generator().manual_seed(keyed_seed(33001, study.snapshot, i)) for i in range(5)
    ]
    token_scale = 1 / (study.student_group_size * study.cfg.episode.max_generated_tokens)
    for index, repairs in enumerate(rolls, start=1):
        group = [study.zeros() for _ in generators]
        local = study.zeros()
        advantages = centered_rewards([float(x.success) for x in repairs]).tolist()
        for repair, adv in zip(repairs, advantages, strict=True):
            for turn in repair.turns:
                if not turn.ids:
                    continue
                current, raw = study.policy.score(
                    turn.prompt,
                    turn.ids,
                    STUDENT_SAMPLING,
                    gradients=True,
                    exact_prefix=not study.cfg.cached_rollout,
                    raw_also=True,
                )
                gap = raw.new_tensor(turn.teacher_logps) - raw.new_tensor(turn.frozen_student_logps)
                if adv:
                    weights = rlsd_advantage(adv, gap, completed)
                    loss = clipped_sum(
                        current, current.new_tensor(turn.logps), weights, study.cfg.clip
                    )
                    study.accumulate(local, loss * token_scale, retain_graph=True)
                for i, generator in enumerate(generators):
                    signal = shuffled_signal(gap, generator)
                    study.accumulate(
                        group[i], -(raw * signal).sum() * token_scale, retain_graph=i < 4
                    )
        add_gradient(rlsd, local, 1 / len(rolls))
        for total, value in zip(outputs, group, strict=True):
            add_gradient(total, value, 1 / len(rolls))
        print(f"Rebuilt shuffled and RLSD gradients for group {index}/{len(rolls)}", flush=True)
    return tuple(outputs), rlsd


def effects(rows):
    results = []
    for fresh in (False, True):
        for proposer in (False, True):
            values = {
                r["variant"]: r["probe"]["utility"]
                for r in rows
                if (r["fresh"], r["proposer"]) == (fresh, proposer) and r["status"] == "ok"
            }
            results.append(
                {
                    "fresh": fresh,
                    "proposer": proposer,
                    "factorial": factorial(values),
                    "GG_minus_fixed": values["GG"] - values["fixed"],
                    "RLSD_minus_baseline": (
                        values["RLSD"] - values["baseline"] if "RLSD" in values else None
                    ),
                    "RLSD_minus_GG": values["RLSD"] - values["GG"] if "RLSD" in values else None,
                    "gated_stratum_utility": {
                        k.removeprefix("omit_"): values["GG"] - v
                        for k, v in values.items()
                        if k.startswith("omit_")
                    },
                    "GG_minus_shuffle": [
                        values["GG"] - v for k, v in values.items() if k.startswith("shuffle")
                    ],
                }
            )
    return results


def runtime_receipt(args, original, runtime):
    historical = all(runtime[key] == original[key] for key in RUNTIME_KEYS)
    if args.device_evidence is None:
        if not historical or args.device_evidence_sha256 is not None:
            raise ValueError("Historical runtime mismatch. Supply a completed device diagnostic.")
        return {"mode": "historical"}

    report_path = args.device_evidence / "diagnostic.json"
    if file_hash(report_path) != args.device_evidence_sha256:
        raise ValueError("Device diagnostic was not pinned")
    frozen = read_json(args.device_evidence / "frozen.json")
    report = read_json(report_path)
    inputs = frozen["inputs"]
    identity = digest(inputs)
    if (
        historical
        or inputs["purpose"] != "device-compatibility-only"
        or frozen["identity"] != identity
        or report["identity"] != identity
        or not frozen["isolation"]["ready"]
        or not report["roundtrip"]["marker_sha256"]
        or any(runtime[key] != inputs["execution"][key] for key in RUNTIME_KEYS)
        or any(runtime[key] != original[key] for key in RUNTIME_KEYS if key != "device")
        or inputs["original_execution"]["device"] != original["device"]
        or tuple(inputs["compute_capability"]) != torch.cuda.get_device_capability(0)
        or inputs["cuda"] != torch.version.cuda
    ):
        raise ValueError("Device diagnostic is incompatible with the replay runtime")

    repeats = [read_json(args.device_evidence / f"repeat-{index}.json") for index in range(3)]
    for repeat in repeats:
        if repeat["identity"] != identity or not repeat["metrics"]["optimizer_step"]:
            raise ValueError("Device diagnostic has an incomplete replay")
    if len({repeat["snapshot"] for repeat in repeats}) != 1:
        raise ValueError("Device diagnostic did not reproduce the adapter across repeats")
    for field in ("support_exits", "joint_clip"):
        comparison = report["comparisons"][field]
        observed = [repeat["metrics"][field] for repeat in repeats]
        if observed != comparison["repeats"] or any(
            value != comparison["archived"] for value in observed
        ):
            raise ValueError(f"Device diagnostic changed archived {field}")
    return {
        "mode": "portable_exploratory",
        "diagnostic": identity,
        "diagnostic_sha256": args.device_evidence_sha256,
        "runtime_target": inputs["target"],
        "archived_update_difference": report["comparisons"]["update_norm"],
    }


def gradients(study, batch, reference, *, core_only=False):
    groups, rolls = complete_groups(batch)
    rl, g, u = study.zeros(), study.zeros(), study.zeros()
    strata = {}
    for index, repairs in enumerate(rolls, start=1):
        task_rl, gated, _ = study.student_gradient(repairs, gated=True, use_sd=True)
        successes = sum(x.success for x in repairs)
        if not core_only:
            if successes not in strata:
                strata[successes] = study.zeros()
            add_gradient(strata[successes], gated, 1 / len(rolls))
        _, ungated, _ = study.student_gradient(repairs, gated=False, use_sd=True)
        for dest, grad in ((rl, task_rl), (g, gated), (u, ungated)):
            add_gradient(dest, grad, 1 / len(rolls))
        print(f"Rebuilt student gradients for archived group {index}/{len(rolls)}", flush=True)
    proposer, _ = study.proposer_gradient(groups)
    if core_only:
        return Batch(rl, proposer, g, u, reference)
    return Batch(
        rl, proposer, g, u, reference, *extra_gradients(study, rolls), gated_by_success=strata
    )


def load_verifier_progress(path: Path, checksum: str, frozen: dict, families: dict) -> dict:
    if file_hash(path) != checksum:
        raise ValueError("Verifier progress checksum differs")
    progress = read_json(path)
    selection = frozen["verifier_selection"]["variants"]
    seeds = frozen["verification_seeds"]
    if progress["identity"] != digest(frozen) or not progress["branches"].keys() <= set(selection):
        raise ValueError("Verifier progress belongs to different frozen inputs")
    for branch in progress["branches"].values():
        for task, row in branch["attempts"].items():
            if (
                task not in seeds
                or row["task"] != task
                or row["family"] != families[task]
                or row["seed"] != seeds[task]
            ):
                raise ValueError("Verifier partial result has a different task, family, or seed")
    return progress


def run(args):
    manifest = read_json(args.manifest)
    cfg, state, record, after, batch = verified_inputs(args.root, manifest)
    fixed = None
    if args.fixed_plan:
        fixed = fixed_inputs(args.root, manifest, record, args.fixed_plan, args.fixed_plan_sha256)
    runtime = execution_identity()
    execution = runtime_receipt(args, record["identity"]["execution"], runtime)
    if args.output.resolve().is_relative_to(args.root.resolve()):
        raise ValueError("Keep diagnostic outputs outside the recovery tree")
    sandbox = SandboxBackend(
        cfg.sandbox.model_copy(update={"remote_url": os.environ["SELFPLAY_WORKER_URL"]})
    )
    sandbox.preflight()
    repository = PdbRepository(args.data)
    if (
        repository.hash != record["identity"]["data"]
        or sandbox.identity() != record["identity"]["worker"]
    ):
        raise ValueError("Worker or dataset identity changed")
    check_canary(sandbox, repository)
    args.output.mkdir(parents=True, exist_ok=False)
    study = Task21Study(
        cfg,
        record["identity"]["arm"],
        SharedPolicy(cfg),
        sandbox,
        repository,
        args.output,
        runtime,
        mode="shared",
    )
    restore_snapshot(study, state, record)
    references = read_json(args.references)
    tokens = [[r[k] for k in ("task_id", "prompt", "targets", "mask")] for r in references["rows"]]
    if (
        digest(tokens) != REFERENCE_TOKENS
        or references["worker"] != sandbox.identity()
        or references["data"] != repository.hash
    ):
        raise ValueError("Wrong historical reference")
    refs = Task22Study.tokenized(references)
    if (
        file_hash(args.cohort) != args.cohort_sha256
        or args.cohort_sha256 != "50a2400dd0972eee50444296f706c80c11e0de58beec12c7d57ec2c27259cea9"
    ):
        raise ValueError("Unfrozen diagnostic cohort")
    cohorts = read_json(args.cohort)["cohorts"]
    examples = cohorts["probe_ce"]
    verification = cohorts["probe_verify"] if args.verifier else []
    paired = [
        (TaskSpec.model_validate(row["task"]), PdbOracle.model_validate(row["oracle"]))
        for row in verification
    ]
    verifier_variants = set(args.verifier_variants or ())
    seeds = {
        task.task_id: keyed_seed(35001, record["snapshot"], task.task_id) for task, _ in paired
    }
    if len(seeds) != len(paired) or (args.verifier and not seeds):
        raise ValueError("Duplicate or missing verifier tasks")
    history = [
        (t.parent_id, o.provenance["family_id"])
        for split in repository.partition_names()
        for t, o in repository.tasks(split)
    ]
    history.extend((r["parent_id"], r["family_id"]) for r in references["rows"])
    parents, families = map(set, zip(*history, strict=True))
    if any(
        r["oracle"]["provenance"]["family_id"] in families or r["task"]["parent_id"] in parents
        for r in examples + verification
    ):
        raise ValueError("Overlapping probe")
    probe, rejected = tokenized_probe(study, examples)
    if len(probe) < 24:
        raise ValueError("Inadequate probe coverage")
    frozen = {
        "manifest": manifest["identity_sha256"],
        "runtime": runtime,
        "execution_scope": execution,
        "replay_source_sha256": file_hash(Path(__file__)),
        "mechanism_source_sha256": file_hash(
            Path(__file__).resolve().parents[1] / "src/selfplay_opsd/mechanism.py"
        ),
        "core_only": args.core_only,
        "probe": digest(probe),
        "verification_seeds": seeds,
        "rejected": rejected,
        "cohort": args.cohort_sha256,
        "batch": after["batch"],
    }
    if verifier_variants:
        frozen["verifier_selection"] = {
            "variants": sorted(verifier_variants),
            "fresh": False,
            "proposer": True,
        }
    if fixed is not None:
        frozen["fixed_data"] = {
            "plan_sha256": args.fixed_plan_sha256,
            "arm": fixed[0]["arm"],
            "batches": len(fixed[1]),
            "source_sha256": file_hash(Path(__file__).with_name("replay_fixed_batches.py")),
        }
    progress_path = args.output / "verifier-progress.json"
    progress: dict = {"identity": digest(frozen), "branches": {}}
    if args.resume_verifier:
        families = {task.task_id: oracle.provenance["family_id"] for task, oracle in paired}
        progress = load_verifier_progress(
            args.resume_verifier, args.resume_verifier_sha256, frozen, families
        )
    atomic_json(args.output / "frozen.json", frozen)
    if verifier_variants:
        atomic_json(progress_path, progress)
    anchor = selected_states(study.policy, probe)
    baseline = mean(ce(study, probe))
    ref_base = mean(ce(study, refs))

    def verify(variant, fresh, proposer):
        if verifier_variants and (fresh or not proposer or variant not in verifier_variants):
            return []
        attempts: dict = {}
        if verifier_variants:
            current = study.policy.version()
            branch = progress["branches"].setdefault(variant, {"snapshot": current, "attempts": {}})
            if branch["snapshot"] != current:
                raise ValueError("Resumed verifier branch did not reconstruct the same adapter")
            attempts = branch["attempts"]
        for task, oracle in paired:
            key = task.task_id
            if key in attempts:
                continue
            roll = study.repair_episode(task, oracle, seeds[key])
            if roll.task_id != key or roll.seed != seeds[key]:
                raise ValueError("Verifier used a different task or sampling seed")
            attempts[key] = {
                "task": key,
                "family": oracle.provenance["family_id"],
                "seed": roll.seed,
                "verifier": roll.verifier_status,
                **roll.metrics(),
            }
            if verifier_variants:
                atomic_json(progress_path, progress)
                print(f"Verified {len(attempts)}/{len(paired)} attempts for {variant}", flush=True)
        return [attempts[task.task_id] for task, _ in paired]

    def measure():
        return {
            "edit_forward_kl": divergence(
                study.policy, anchor, selected_states(study.policy, probe)
            ),
            "utility": baseline - mean(ce(study, probe)),
            "reference_utility": ref_base - mean(ce(study, refs)),
        }

    restore_snapshot(study, state, record)
    if fixed is not None:
        plan, paths = fixed
        continue_batches(
            study,
            plan,
            paths,
            frozen,
            args.output,
            measure,
            verify,
            complete_groups,
            stop_after=args.stop_after_batches,
            resume=args.resume_fixed,
            resume_sha256=args.resume_fixed_sha256,
        )
        return
    started = time.monotonic()
    vectors = gradients(study, batch, study.reference_gradient(refs), core_only=args.core_only)
    gradients_seconds = time.monotonic() - started
    print("Archived batch gradients reconstructed. Evaluating paired updates.", flush=True)
    rows = replay(study.policy, vectors, cfg.grad_clip, measure, verify=verify)
    atomic_json(
        args.output / "diagnostics.json",
        {
            "identity": digest(frozen),
            "archived": after["metrics"]["shared"],
            "runtime_measurements": {
                "gradient_seconds": gradients_seconds,
                "paired_updates_and_probes_seconds": time.monotonic() - started - gradients_seconds,
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            },
            "groups": [
                {
                    "successes": sum(x.success for x in group),
                    "trajectories": [x.metrics() for x in group],
                }
                for group in complete_groups(batch)[1]
            ],
            "decomposition": decompose(vectors),
            "effects": effects(rows),
            "rows": rows,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("root", "manifest", "data", "references", "cohort", "output"):
        parser.add_argument("--" + field, type=Path, required=True)
    parser.add_argument("--cohort-sha256", required=True)
    parser.add_argument("--fixed-plan", type=Path, help="Pinned four- or sixteen-batch plan")
    parser.add_argument("--fixed-plan-sha256")
    parser.add_argument("--stop-after-batches", type=int, choices=(4, 8, 12, 16))
    parser.add_argument(
        "--resume-fixed", type=Path, help="Verified continuation checkpoint directory"
    )
    parser.add_argument("--resume-fixed-sha256", help="Pinned continuation complete.json digest")
    parser.add_argument("--device-evidence", type=Path, help="Completed compatibility diagnostic")
    parser.add_argument("--device-evidence-sha256", help="Trusted digest of diagnostic.json")
    parser.add_argument(
        "--core-only", action="store_true", help="Skip shuffled, RLSD and reward-stratum variants"
    )
    parser.add_argument(
        "--verifier", action="store_true", help="Also run the frozen paired Task 28 verifier panel"
    )
    parser.add_argument(
        "--verifier-variants",
        nargs="+",
        choices=(
            "baseline",
            "GG",
            "UG",
            "UU",
            "GU",
            "fixed",
            "RLSD",
            *(f"shuffle{i}" for i in range(5)),
        ),
        help="Limit verifier rollouts to these restored-moment branches with the proposer",
    )
    parser.add_argument(
        "--resume-verifier", type=Path, help="Version-verified partial verifier result"
    )
    parser.add_argument("--resume-verifier-sha256", help="Pinned partial verifier result SHA-256")
    args = parser.parse_args()
    if bool(args.resume_verifier) != bool(args.resume_verifier_sha256):
        parser.error("Verifier progress requires its SHA-256")
    if args.resume_verifier and not args.verifier_variants:
        parser.error("Resuming verifier progress requires the original --verifier-variants")
    if args.verifier_variants and not args.verifier:
        parser.error("--verifier-variants requires --verifier")
    if args.core_only and any(
        name == "RLSD" or name.startswith("shuffle") for name in args.verifier_variants or ()
    ):
        parser.error("--core-only omits RLSD and shuffled variants")
    if bool(args.fixed_plan) != bool(args.fixed_plan_sha256):
        parser.error("A fixed-data plan requires its SHA-256")
    if bool(args.resume_fixed) != bool(args.resume_fixed_sha256):
        parser.error("A fixed-data checkpoint requires its complete.json SHA-256")
    if (args.resume_fixed or args.stop_after_batches) and not args.fixed_plan:
        parser.error("A fixed-data segment requires a pinned plan")
    if args.fixed_plan and (args.core_only or args.verifier_variants):
        parser.error(
            "A fixed-data plan selects the objective and cannot use one-step variant flags"
        )
    run(args)
