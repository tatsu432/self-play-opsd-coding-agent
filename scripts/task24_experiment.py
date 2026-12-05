"""Run or independently verify a frozen Task 24 evaluation cell on Yale."""

from __future__ import annotations

import argparse
import fcntl
import os
import signal
import time
from dataclasses import asdict
from pathlib import Path
from typing import cast

import torch
from task23_experiment import check_canary, checked_inputs, load_policy, stopped
from transformers import AutoTokenizer

from selfplay_opsd.core import TaskSpec, digest, read_json
from selfplay_opsd.mutations import replace_span
from selfplay_opsd.pdb_verifier import PdbEnvironment, PdbOracle, verify_pdb
from selfplay_opsd.policy import HFPolicy
from selfplay_opsd.refinement_evaluation import (
    EvaluationRecords,
    balanced_selection,
    debugging_proxies,
)
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.task19_policy import MODEL, REVISION, STUDENT_SAMPLING, visibility
from selfplay_opsd.task19_protocol import STUDENT_TOOLS, parse_call
from selfplay_opsd.task19_rollout import repair
from selfplay_opsd.task21 import PdbRepository
from selfplay_opsd.task24 import (
    NAMESPACE,
    behavior_diagnostics,
    episode_limits,
    evaluation_seed,
    fixed_prompt_source,
    frozen_order,
    intermediate_states,
    parity_digest,
)

ROOT = Path("/runs") / NAMESPACE
PRIMARY = "primary_final"


def selected_cases(repository: PdbRepository, identity: dict) -> list[tuple[TaskSpec, PdbOracle]]:
    split = identity["split"]
    if split == PRIMARY:
        cases = [(task, cast(PdbOracle, oracle)) for task, oracle in repository.tasks(split)]
    else:
        path = Path("/runs") / identity["ood_relative"]
        if file_hash(path) != identity["ood_sha256"]:
            raise ValueError("Transfer evaluation requires the frozen accepted manifest")
        cases = [
            (TaskSpec.model_validate(row["task"]), PdbOracle.model_validate(row["oracle"]))
            for row in read_json(path)["cohorts"][split]
        ]
    if identity.get("balanced_count"):
        order = balanced_selection(
            [
                (
                    oracle.provenance["family_id"],
                    task.task_id,
                    oracle.provenance["source_dataset"],
                    oracle.provenance["bug_type"],
                )
                for task, oracle in cases
            ],
            identity["balanced_count"],
        )
    else:
        order = frozen_order(
            ((oracle.provenance["family_id"], task.task_id) for task, oracle in cases),
            subset=identity["subset"],
        )
    if not order or order != identity["tasks"]:
        raise ValueError("Cell does not use the complete frozen task ordering")
    by_task = {task.task_id: (task, oracle) for task, oracle in cases}
    return [by_task[task] for task in order]


def run(
    output: Path,
    limit: int,
    *,
    offline: bool,
    probe: bool,
    records: EvaluationRecords | None = None,
) -> None:
    manifest = read_json(output / "manifest.json")
    identity = manifest["identity"]
    config, worker, repository = checked_inputs(manifest)
    cases = selected_cases(repository, identity)
    component_cases = {}
    if records and offline and identity["split"] == "fresh_multiple":
        accepted = read_json(Path("/runs") / identity["ood_relative"])
        component_cases = {
            row["task"]["task_id"]: row.get("diagnostics", {}).get(
                "component_hidden_case_indices", []
            )
            for row in accepted["cohorts"]["fresh_multiple"]
        }
    physical, advertised = episode_limits(config.episode, identity["kind"], identity["context"])
    if (physical.model_dump(mode="json"), advertised.model_dump(mode="json")) != (
        identity["enforced"],
        identity["advertised"],
    ):
        raise ValueError("Frozen budgets differ from the selected policy")
    check_canary(worker, repository)
    policy = None if offline else load_policy(config, manifest)
    if probe:
        assert policy is not None
        # Exercise both long prefill and further cached decode near the ceiling.
        window = physical.max_student_sequence_tokens
        base_prompt = policy.encode(
            [{"role": "user", "content": "Runtime context probe."}], [], False
        )
        padding = policy.tokenizer.encode(" test", add_special_tokens=False)
        length = window - 32 - len(base_prompt)
        prompt = (padding * (1 + length // len(padding)))[:length] + base_prompt
        policy.generate(prompt, 32, 24000, thinking=True, sampling=STUDENT_SAMPLING, cached=True)
        atomic_json(
            output / "context-probe.json",
            {
                "identity": identity,
                "context": window,
                "peak_gpu_bytes": torch.cuda.max_memory_allocated(),
            },
        )
        return

    prefix_tokenizer = (
        AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
        if (offline and identity["kind"] == "generous" and records is None)
        else None
    )
    eval_config = config.model_copy(update={"episode": physical})
    rows = []
    for index, (task, oracle) in enumerate(cases):
        if stopped() or (limit and index >= limit):
            break
        seed = evaluation_seed(
            config.seed, identity["inference_seed"], identity["split"], task.task_id
        )
        key = {"task": task.task_id, "seed": seed, "evaluation": manifest["identity_sha256"]}
        location = output / "tasks" / f"{task.task_id}.json"
        row = (
            records.get(f"episode:{task.task_id}")
            if records
            else (read_json(location) if location.is_file() else None)
        )
        if row is not None:
            if row["identity"] != key:
                raise ValueError("Cached episode identity differs from frozen cell")
        elif offline:
            raise ValueError("Offline verification requires complete inference records")
        else:
            assert policy is not None
            turns: list[dict] = []
            started = time.monotonic()
            result = repair(
                policy,
                worker,
                eval_config,
                task,
                oracle,
                seed,
                environment=PdbEnvironment,
                advertised=None if advertised == physical else advertised,
                record_turn=turns.append,
            )
            parity = identity.get("archived_parity", {}).get(task.task_id)
            if parity is not None and parity_digest(result.model_dump(mode="json")) != parity:
                raise ValueError(
                    f"Task {task.task_id} did not reproduce the archived scientific behavior"
                )
            row = {
                "identity": key,
                "task_id": task.task_id,
                "family": oracle.provenance["family_id"],
                **result.metrics(),
                "wall_seconds": time.monotonic() - started,
                "verifier_status": result.verifier_status,
                "final_source_hash": result.final_source_hash,
            }
            row = {"episode": row, "turns": turns, "identity": key}
            if records:
                records.write(f"episode:{task.task_id}", row)
            else:
                atomic_json(location, row)
        episode = row["episode"]
        if offline:

            def verify(source: str, task: TaskSpec = task, oracle: PdbOracle = oracle) -> bool:
                receipt_key = digest(
                    [
                        task.task_id,
                        digest(source),
                        oracle.model_dump(mode="json"),
                        identity["checkpoint_identity"]["worker"],
                    ]
                )
                path = ROOT / "offline-cache" / f"{receipt_key}.json"
                saved = (
                    records.get(f"verify:{receipt_key}")
                    if records
                    else (read_json(path) if path.is_file() else None)
                )
                if saved is None:
                    checked = verify_pdb(worker, source, task, oracle)
                    saved = {"passed": checked.passed, "seconds": checked.seconds}
                    if records:
                        records.write(f"verify:{receipt_key}", saved)
                    else:
                        atomic_json(path, saved)
                return saved["passed"]

            receipt = output / "offline" / f"{task.task_id}.json"
            trace_sha = digest(row) if records else file_hash(location)
            outcome = (
                records.get(f"offline:{task.task_id}")
                if records
                else (read_json(receipt) if receipt.is_file() else None)
            )
            if outcome is not None:
                if outcome["trace_sha256"] != trace_sha:
                    raise ValueError("Offline receipt belongs to a different trajectory")
            else:
                states = intermediate_states(task.initial_source, row["turns"], verify)
                if (states[-1].passed, states[-1].source_hash) != (
                    episode["success"],
                    episode["final_source_hash"],
                ):
                    raise ValueError(
                        "Offline final state does not reproduce the live final verifier"
                    )
                cutoffs = {}
                if prefix_tokenizer is not None:
                    env = PdbEnvironment(task, oracle, worker, cast(HFPolicy, None))
                    markers = {
                        marker: prefix_tokenizer.convert_tokens_to_ids(marker)
                        for marker in (
                            "<think>",
                            "</think>",
                            "<tool_call>",
                            "</tool_call>",
                            "<|im_end|>",
                            "<|endoftext|>",
                        )
                    }
                    eos = {markers["<|im_end|>"], markers["<|endoftext|>"]}

                    def parse_prefix(ids: list[int], markers=markers, eos=eos) -> tuple[str, dict]:
                        _, visible = visibility(ids, markers, eos, True)
                        text = prefix_tokenizer.decode(
                            visible, skip_special_tokens=False, clean_up_tokenization_spaces=False
                        )
                        return parse_call(text, STUDENT_TOOLS)

                    def replace(source: str, args: dict, env=env) -> str:
                        if args["path"] != "src/solution.py":
                            raise ValueError("File path is not allowlisted")
                        env.source = source
                        return env.replace_source(args["old_text"], args["new_text"])

                    for cutoff in (4096, 8192, 12288, 16384):
                        source = fixed_prompt_source(
                            task.initial_source, row["turns"], cutoff, parse_prefix, replace
                        )
                        cutoffs[str(cutoff)] = verify(source)
                behavior = behavior_diagnostics(episode, row["turns"], states)
                if records:
                    source = task.initial_source
                    for turn in row["turns"]:
                        if (
                            turn["call"]
                            and turn["call"][0] == "replace_text"
                            and turn["result"] == "accepted"
                        ):
                            args = turn["call"][1]
                            source = replace_span(source, args["old_text"], args["new_text"])
                    initial_result = verify_pdb(worker, task.initial_source, task, oracle)
                    final_result = (
                        initial_result
                        if source == task.initial_source
                        else verify_pdb(worker, source, task, oracle)
                    )
                    offset = len(oracle.public_cases)
                    behavior |= debugging_proxies(
                        task.initial_source,
                        oracle.correct_source,
                        source,
                        initial_result.details[offset:],
                        final_result.details[offset:],
                        component_cases.get(task.task_id, []),
                    )
                outcome = {
                    "trace_sha256": trace_sha,
                    "episode": episode,
                    "states": [asdict(state) for state in states],
                    "behavior": behavior,
                    "fixed_prompt_prefix": cutoffs,
                }
                if records:
                    records.write(f"offline:{task.task_id}", outcome)
                else:
                    atomic_json(receipt, outcome)
            rows.append(outcome)
        else:
            rows.append(episode)
    name = "complete-offline.json" if offline else "complete.json"
    if len(rows) == len(cases):
        atomic_json(output / name, {"identity": identity, "rows": rows})
    elif not offline and limit and len(rows) == limit:
        atomic_json(output / "timing.json", {"identity": identity, "rows": rows})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--limit", choices=(0, 8), default=0, type=int)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--probe", action="store_true")
    args = parser.parse_args()
    if (
        args.output.parent != ROOT
        or not args.output.is_dir()
        or os.environ.get("SLURM_JOB_ACCOUNT") != "cpsc4880"
        or not os.getenv("SLURM_JOB_ID")
        or not os.getenv("SELFPLAY_WORKER_TOKEN")
        or os.getenv("SELFPLAY_ALLOCATED_GPU_COUNT", "0") != ("0" if args.offline else "1")
    ):
        raise RuntimeError("Task 24 requires the guarded Yale worker and matching allocation")
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: None)
    signal.signal(signal.SIGUSR1, lambda *_: None)
    with (args.output / ".lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.output, args.limit, offline=args.offline, probe=args.probe)


if __name__ == "__main__":
    main()
