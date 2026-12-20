"""Qualify or evaluate the frozen repair panel on the portable verifier."""

from __future__ import annotations

import argparse
import os
import time
from collections import Counter
from pathlib import Path

from replay_batch import restored_path, runtime_receipt, verified_snapshot
from run_portable_online import ENDPOINT, STUDY
from task19_experiment import execution_identity
from task23_experiment import check_canary

from selfplay_opsd.config import SandboxConfig
from selfplay_opsd.core import TaskSpec, digest, read_json
from selfplay_opsd.mutations import replace_span
from selfplay_opsd.pdb_verifier import PdbEnvironment, PdbOracle, verify_pdb
from selfplay_opsd.refinement_evaluation import changed_locations
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import CheckpointManager, atomic_json, file_hash
from selfplay_opsd.task19_policy import SharedPolicy
from selfplay_opsd.task19_rollout import repair
from selfplay_opsd.task21 import PdbRepository
from selfplay_opsd.task24 import episode_limits, evaluation_seed
from selfplay_opsd.task25 import RUNTIME_KEYS


def panel_cases(path: Path, checksum: str) -> list[tuple[TaskSpec, PdbOracle]]:
    if file_hash(path) != checksum:
        raise ValueError("Panel checksum differs from the frozen evaluation")
    panel = read_json(path)
    identity, rows = panel["identity"], panel["records"]
    if (
        identity["dataset"] != "independent_panel_v1"
        or panel["identity_sha256"] != digest(identity)
        or identity["records_sha256"] != digest(rows)
        or len(rows) != 200
    ):
        raise ValueError("Expected the frozen 200-task panel")
    cases = [
        (TaskSpec.model_validate(row["task"]), PdbOracle.model_validate(row["oracle"]))
        for row in rows
    ]
    if (
        len({task.task_id for task, _ in cases}) != len(cases)
        or len({task.parent_id for task, _ in cases}) != len(cases)
        or any(
            task.task_id != oracle.task_id or task.parent_id != oracle.provenance["family_id"]
            for task, oracle in cases
        )
        or Counter(oracle.provenance["source"] for _, oracle in cases) != identity["source_counts"]
    ):
        raise ValueError("Frozen panel task or source identities differ")
    return cases


def qualify(args, worker, cases):
    checks = {}
    unchanged = {}
    prior_passes = {}
    if args.prior_panel:
        if file_hash(args.prior_qualification) != args.prior_qualification_sha256:
            raise ValueError("The earlier qualification receipt is not pinned")
        prior = read_json(args.prior_qualification)
        earlier = panel_cases(args.prior_panel, args.prior_panel_sha256)
        if (
            prior["panel_sha256"] != args.prior_panel_sha256
            or prior["worker"] != worker.identity()
            or prior["passes"].keys() != {task.task_id for task, _ in earlier}
        ):
            raise ValueError("Earlier panel qualification uses different inputs or worker")
        unchanged = {task.task_id: (task, oracle) for task, oracle in earlier}
        prior_passes = prior["passes"]
    for task, oracle in cases:
        if prior_passes.get(task.task_id) is True and unchanged.get(task.task_id) == (task, oracle):
            checks[task.task_id] = True
            continue
        reference = verify_pdb(worker, oracle.correct_source, task, oracle)
        mutant = verify_pdb(worker, task.initial_source, task, oracle)
        public = len(oracle.public_cases)
        checks[task.task_id] = (
            reference.passed
            and not mutant.runtime_failures
            and len(mutant.details) == public + len(oracle.hidden_cases)
            and not all(mutant.details[:public])
            and not all(mutant.details[public:])
        )
    atomic_json(
        args.output / "qualification.json",
        {
            "panel_sha256": args.panel_sha256,
            "worker": worker.identity(),
            "passes": checks,
        },
    )
    if not all(checks.values()):
        raise ValueError("The portable worker did not reproduce every qualification witness")


def portable_endpoint(args, manifest, cfg, runtime, historical):
    if file_hash(args.online_protocol) != args.online_protocol_sha256:
        raise ValueError("The online evaluation protocol must be pinned")
    protocol = read_json(args.online_protocol)
    if (
        protocol["study"] != STUDY
        or protocol["endpoint"] != ENDPOINT
        or protocol["inference_seed"] != args.inference_seed
        or protocol["evaluation_budget"] != "original"
        or protocol["evaluation_tasks"] != 200
        or cfg.seed not in protocol["training_seeds"]
    ):
        raise ValueError("The portable endpoint does not use the frozen evaluation protocol")
    checkpoint = restored_path(args.root, args.online_checkpoint)
    marker = file_hash(checkpoint / "complete.json")
    if marker != args.online_checkpoint_sha256:
        raise ValueError("The portable endpoint checkpoint is not pinned")
    state, record = CheckpointManager.load(checkpoint)
    lineage = record["identity"]
    execution = lineage["execution"]
    cfg = cfg.model_copy(update={"study": STUDY})
    if (
        record["episodes"] != ENDPOINT
        or lineage["study"] != STUDY
        or lineage["science"] != cfg.science
        or lineage["arm"] != "B"
        or lineage["initial"] != historical["snapshot"]
        or execution.get("anchor") != manifest["identity_sha256"]
        or execution.get("online_protocol_sha256") != args.online_protocol_sha256
        or execution.get("objective") not in protocol["objectives"]
        or any(execution[key] != runtime[key] for key in RUNTIME_KEYS)
    ):
        raise ValueError("Portable endpoint does not match the frozen online study and runtime")
    return (
        cfg,
        state,
        record,
        {
            "method": execution["objective"],
            "online_protocol_sha256": args.online_protocol_sha256,
            "checkpoint_sha256": marker,
        },
    )


def evaluate(args, worker, repository, cases):
    if file_hash(args.qualification) != args.qualification_sha256:
        raise ValueError("The qualification receipt is not pinned")
    proof = read_json(args.qualification)
    if (
        proof["panel_sha256"] != args.panel_sha256
        or proof["worker"] != worker.identity()
        or proof["passes"] != {task.task_id: True for task, _ in cases}
    ):
        raise ValueError("Worker or panel differs from the qualification receipt")
    manifest = read_json(args.manifest)
    cfg, state, record, _ = verified_snapshot(args.root, manifest)
    if cfg.sandbox != SandboxConfig.model_validate(read_json(args.control)["sandbox"]):
        raise ValueError("Selected worker settings differ from the input checkpoint")
    runtime = execution_identity()
    execution = runtime_receipt(args, record["identity"]["execution"], runtime)
    endpoint = {"method": manifest["method"]}
    if args.online_checkpoint:
        cfg, state, record, endpoint = portable_endpoint(args, manifest, cfg, runtime, record)
    if (record["identity"]["worker"], record["identity"]["data"]) != (
        worker.identity(),
        repository.hash,
    ):
        raise ValueError("Checkpoint worker or training data identity changed")
    budget, _ = episode_limits(cfg.episode, "original")
    cfg = cfg.model_copy(update={"episode": budget})
    identity = {
        "panel_sha256": args.panel_sha256,
        "qualification_sha256": args.qualification_sha256,
        "manifest": manifest["identity_sha256"],
        "runtime": runtime,
        "execution_scope": execution,
        "budget": budget.model_dump(mode="json"),
        "inference_seed": args.inference_seed,
        **endpoint,
        "training_seed": manifest["seed"],
        "checkpoint_episodes": record["episodes"],
        "source_sha256": file_hash(Path(__file__)),
    }
    stop = min(args.start + args.count, len(cases))
    selected = cases[args.start : stop]
    if not selected:
        raise ValueError("The evaluation slice is empty")
    frozen = {
        "identity": identity,
        "start": args.start,
        "stop": stop,
        "tasks": [t.task_id for t, _ in selected],
    }
    atomic_json(args.output / "frozen.json", frozen)
    policy = SharedPolicy(cfg)
    policy.restore(state["policy"])
    if policy.version() != record["snapshot"]:
        raise ValueError("The restored evaluation policy changed")

    rows = []
    for task, oracle in selected:
        seed = evaluation_seed(cfg.seed, args.inference_seed, task.split, task.task_id)
        events = []
        started = time.monotonic()
        result = repair(
            policy,
            worker,
            cfg,
            task,
            oracle,
            seed,
            environment=PdbEnvironment,
            record_turn=events.append,
        )
        final = task.initial_source
        for event in events:
            call = event["call"]
            if call and call[0] == "replace_text" and event["result"] == "accepted":
                final = replace_span(final, call[1]["old_text"], call[1]["new_text"])
        if digest(final) != result.final_source_hash:
            raise ValueError("Accepted edit sequence differs from the final repair")
        edited = changed_locations(task.initial_source, final)
        canonical = changed_locations(task.initial_source, oracle.correct_source)
        rows.append(
            {
                "task": task.task_id,
                "family": task.parent_id,
                "source": oracle.provenance["source"],
                "seed": seed,
                "verifier_status": result.verifier_status,
                **result.metrics(),
                "changed_locations_outside_reference": len(edited - canonical),
                "wall_seconds": time.monotonic() - started,
            }
        )
        atomic_json(
            args.output / "diagnostics.json",
            {
                "identity": digest(frozen),
                "completed": len(rows) == len(selected),
                "rows": rows,
            },
        )
        print(f"Completed {len(rows)}/{len(selected)} panel attempts", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("panel", "control", "data", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--panel-sha256", required=True)
    parser.add_argument("--qualify", action="store_true")
    for name in ("root", "manifest", "qualification", "device-evidence"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--qualification-sha256")
    parser.add_argument("--prior-panel", type=Path)
    parser.add_argument("--prior-panel-sha256")
    parser.add_argument("--prior-qualification", type=Path)
    parser.add_argument("--prior-qualification-sha256")
    parser.add_argument("--device-evidence-sha256")
    parser.add_argument("--online-checkpoint", help="Path under the restore root")
    parser.add_argument("--online-checkpoint-sha256")
    parser.add_argument("--online-protocol", type=Path)
    parser.add_argument("--online-protocol-sha256")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--count", type=int, default=200)
    parser.add_argument("--inference-seed", type=int, default=36001)
    args = parser.parse_args()
    if not args.qualify and not all(
        (args.root, args.manifest, args.qualification, args.qualification_sha256)
    ):
        parser.error("Evaluation requires a snapshot and pinned portable qualification")
    online = (
        args.online_checkpoint,
        args.online_checkpoint_sha256,
        args.online_protocol,
        args.online_protocol_sha256,
    )
    if any(online) and (args.qualify or not all(online)):
        parser.error("Online evaluation requires the pinned endpoint and study protocol")
    prior = (
        args.prior_panel,
        args.prior_panel_sha256,
        args.prior_qualification,
        args.prior_qualification_sha256,
    )
    if any(prior) and (not args.qualify or not all(prior)):
        parser.error(
            "Reusing qualifications requires the earlier panel and receipt with their SHA-256 digests"
        )
    if args.start < 0 or args.count < 1:
        parser.error("Select a nonempty panel slice")
    os.umask(0o077)
    cases = panel_cases(args.panel, args.panel_sha256)
    sandbox = SandboxConfig.model_validate(read_json(args.control)["sandbox"])
    worker = SandboxBackend(
        sandbox.model_copy(update={"remote_url": os.environ["SELFPLAY_WORKER_URL"]})
    )
    worker.preflight()
    repository = PdbRepository(args.data)
    check_canary(worker, repository)
    args.output.mkdir(parents=True, exist_ok=False, mode=0o700)
    if args.qualify:
        qualify(args, worker, cases)
    else:
        evaluate(args, worker, repository, cases)


if __name__ == "__main__":
    main()
