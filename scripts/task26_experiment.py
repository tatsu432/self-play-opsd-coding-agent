"""Prepare and verify family-disjoint evaluation and diagnostic cohorts."""

from __future__ import annotations

import argparse
import fcntl
import gzip
import json
import os
import signal
import sqlite3
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

from capture_task21_bcb import available
from prepare_task21 import BCB_SHA, collect_lcb
from prepare_task23_ood import capture_cases, double_mutants, serialized
from task23_experiment import stopped

from selfplay_opsd.core import Case, TaskSpec, digest, read_json
from selfplay_opsd.pdb_data import BCB_TRANSFER, build_task, eligible, families, release_rows
from selfplay_opsd.pdb_verifier import PdbOracle, verify_pdb
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.structured_mutations import mutate_source, sites
from selfplay_opsd.task21 import PdbRepository, Task21Control

ROOT = Path("/runs/repair-selfplay-2026-task26-v1")
TARGETS = {
    "fresh_cross_source": 64,
    "fresh_single": 128,
    "probe_ce": 32,
    "probe_verify": 16,
    "fresh_multiple": 64,
}


def historical_rows(root: Path, transfer: Path) -> list[tuple[TaskSpec, PdbOracle]]:
    pairs = []
    for manifest in sorted(root.glob("*/manifest.json")):
        metadata = read_json(manifest)
        if "bundle_sha256" in metadata:
            repository = PdbRepository(manifest.parent)
            pairs.extend(
                pair for split in repository.partition_names() for pair in repository.tasks(split)
            )
        else:
            payload = read_json(manifest.with_name("pdb.json"))
            checksum = payload.pop("hash")
            if checksum != metadata["hash"] or checksum != digest(payload):
                raise ValueError("Historical feasibility payload differs from its manifest")
            pairs.extend(
                (TaskSpec.model_validate(row["task"]), PdbOracle.model_validate(row["oracle"]))
                for group in payload["partitions"].values()
                for row in group
            )
    pairs.extend(
        (TaskSpec.model_validate(row["task"]), PdbOracle.model_validate(row["oracle"]))
        for rows in read_json(transfer)["cohorts"].values()
        for row in rows
    )
    return pairs


def supplemental_rows(bcb: dict) -> list[tuple[dict, dict]]:
    rows = []
    for key, fixture in sorted(bcb.items()):
        try:
            if available(fixture):
                rows.append(
                    (
                        {
                            "source_dataset": "bigcodebench",
                            "task_id": f"{key}_0",
                            "gt_solution": fixture["code_prompt"]
                            + "\n"
                            + fixture["canonical_solution"],
                            "task_prompt": fixture["instruct_prompt"],
                            "is_buggy": True,
                            "bug_type": "semantic_mutation",
                        },
                        fixture,
                    )
                )
        except (ArithmeticError, KeyError, SyntaxError, TypeError, ValueError):
            continue
    return rows


def mutation_variants(row: dict, fixture: dict, family: str, *, double: bool) -> list[dict]:
    source = row["gt_solution"]
    try:
        edits = [
            (node["path"], operation) for node in sites(source) for operation in node["operations"]
        ]
    except (SyntaxError, TypeError, ValueError):
        return []
    edits = sorted(edits, key=lambda edit: digest([26, family, edit]))[:16]
    sequences = combinations(edits, 2) if double else ((edit,) for edit in edits)
    out = []
    for sequence in sequences:
        paths = [path for path, _ in sequence]
        if double and (
            paths[0][: len(paths[1])] == paths[1] or paths[1][: len(paths[0])] == paths[0]
        ):
            continue
        try:
            components = [mutate_source(source, path, op) for path, op in sequence]
            buggy = mutate_source(components[0], *sequence[1]) if double else components[0]
        except (SyntaxError, TypeError, ValueError):
            continue
        out.append(
            {
                "variant": row
                | {
                    "buggy_code": buggy,
                    "bug_count": len(sequence),
                    "bug_subtype": "two_disjoint_ast_sites" if double else sequence[0][1],
                },
                "family": family,
                "entry": fixture["entry_point"],
                "test": fixture["test"],
                **({"components": components} if double else {}),
            }
        )
        if len(out) == 3:
            break
    return out


def pack_cases(pools: dict) -> dict:
    fixtures = {}
    for groups in pools.values():
        for rows in groups.values():
            for row in rows:
                if "oracle" not in row:
                    continue
                oracle = row["oracle"]
                fields = {
                    name: oracle.pop(name)
                    for name in ("public_cases", "hidden_cases", "correct_source")
                }
                key = digest(fields)
                fixtures.setdefault(key, fields)
                row["fixture"] = key
    return fixtures


def make_candidates(
    pdb: Path, upstream: Path, historical: Path, transfer: Path, output: Path
) -> None:
    if (output / "candidates.json.gz").exists():
        raise ValueError("Candidate inventory already exists")
    releases = release_rows(pdb)
    seen = historical_rows(historical, transfer)
    # A single union includes cross-source near-duplicates and ties against historical fixtures.
    audit = {key: list(rows) for key, rows in releases.items()}
    audit["PDB-Single-Full"].extend(
        {
            "source_dataset": task.parent_id.split(":", 1)[0],
            "task_id": task.parent_id.split(":", 1)[1] + "_0",
            "gt_solution": oracle.correct_source,
        }
        for task, oracle in seen
    )
    bcb_path = upstream / "bigcodebench.json"
    if file_hash(bcb_path) != BCB_SHA:
        raise ValueError("BigCodeBench source bundle differs from its pinned checksum")
    bcb = read_json(bcb_path)
    supplements = supplemental_rows(bcb)
    audit["PDB-Single-Full"].extend(row for row, _ in supplements)
    family = families(audit)
    excluded = {family[task.parent_id] for task, _ in seen}
    lcb, lcb_files = collect_lcb(upstream, releases, False)
    observations = read_json(upstream / "bcb-observations.json")
    prepared, rejections = eligible(releases, lcb, bcb, observations["parents"])
    single: dict[str, list[dict]] = defaultdict(list)
    cross: dict[str, list[dict]] = defaultdict(list)
    multiple: dict[str, list[dict]] = {}
    for task, oracle in prepared["PDB-Single-Full"]:
        key = family[task.parent_id]
        if key in excluded:
            continue
        oracle = oracle.model_copy(update={"provenance": oracle.provenance | {"family_id": key}})
        if oracle.provenance["source_dataset"] == "bigcodebench":
            cross[key].append(serialized(task, oracle, "fresh_cross_source"))
        else:
            single[key].append(serialized(task, oracle, "fresh_single"))
            if key not in multiple:
                variants = double_mutants(task, oracle, key)
                if variants:
                    multiple[key] = variants
    for row, fixture in supplements:
        parent = "bigcodebench:" + row["task_id"].removesuffix("_0")
        key = family[parent]
        if key in excluded:
            continue
        if key not in cross:
            variants = mutation_variants(row, fixture, key, double=False)
            if variants:
                cross[key] = variants
        if key not in multiple:
            variants = mutation_variants(row, fixture, key, double=True)
            if variants:
                multiple[key] = variants
    # Reserve at most 56 native single-bug families for the diagnostic probe.
    # Cross-source families can fill a remaining diagnostic shortfall after
    # the fresh cross-source selection. Family use is checked again by the worker.
    probe_keys = set(sorted(single, key=lambda key: digest([28, "probe-reserve", key]))[:56])
    order = {
        "fresh_cross_source": sorted(
            cross, key=lambda key: (("variant" in cross[key][0]), digest([26, "cross", key]))
        ),
        "fresh_single": sorted(
            single.keys() - probe_keys, key=lambda key: digest([26, "single", key])
        ),
        "fresh_multiple": sorted(multiple, key=lambda key: digest([26, "multiple", key])),
    }
    for split in ("probe_ce", "probe_verify"):
        order[split] = sorted(probe_keys, key=lambda key: digest([28, split, key]))
        order[split] += sorted(
            cross.keys() - single.keys(), key=lambda key: digest([28, split, key])
        )
    pools = {"single": single, "cross": cross, "multiple": multiple}
    payload = {
        "schema": 2,
        "order": order,
        "pools": pools,
        "fixtures": pack_cases(pools),
        "targets": TARGETS,
        "provenance": {
            "historical_families": len(excluded),
            "historical_transfer_sha256": file_hash(transfer),
            "pdb": {p.name: file_hash(p) for p in sorted(pdb.glob("*.parquet"))},
            "lcb": {name: file_hash(upstream / f"matched-{name}.json") for name in lcb_files},
            "bcb_sha256": BCB_SHA,
            "adapter_rejections": dict(rejections),
        },
    }
    output.mkdir(parents=True, exist_ok=True)
    pending = output / "candidates.pending.gz"
    with (
        pending.open("wb") as stream,
        gzip.GzipFile(
            fileobj=stream, mode="wb", mtime=0, filename="", compresslevel=4
        ) as compressed,
    ):
        encoder = json.JSONEncoder(sort_keys=True, separators=(",", ":"))
        buffer: list[str] = []
        for part in encoder.iterencode(payload):
            buffer.append(part)
            if len(buffer) >= 10000:
                compressed.write("".join(buffer).encode())
                buffer.clear()
        compressed.write("".join(buffer).encode())
    pending.replace(output / "candidates.json.gz")
    inventory = {split: len(keys) for split, keys in order.items()}
    atomic_json(output / "inventory.json", inventory)
    print(json.dumps(inventory, sort_keys=True))


def accepted_case(worker: SandboxBackend, row: dict, split: str) -> tuple[dict | None, str]:
    if "variant" in row:
        calls = capture_cases(worker, row)
        if not calls:
            return None, "fixture_capture"
        suite = [Case.model_validate(case) for case in calls]
        try:
            task, oracle = build_task(
                row["variant"],
                ("bcb_call", row["entry"], suite[:1], suite[1:]),
                row["family"],
                BCB_TRANSFER,
                split,
            )
        except (ArithmeticError, SyntaxError, TypeError, ValueError):
            return None, "fixture_build"
    else:
        task = TaskSpec.model_validate(row["task"])
        oracle = PdbOracle.model_validate(row["oracle"])
    if not oracle.public_cases or not oracle.hidden_cases:
        return None, "visibility"
    if {digest(case.args) for case in oracle.public_cases} & {
        digest(case.args) for case in oracle.hidden_cases
    }:
        return None, "visibility_overlap"
    if not verify_pdb(worker, oracle.correct_source, task, oracle).passed:
        return None, "reference"
    original = verify_pdb(worker, task.initial_source, task, oracle)
    if original.passed or not original.semantic_failures:
        return None, "bug_not_detected"
    result = serialized(task, oracle, split)
    if split == "fresh_multiple":
        components = row.get("components", [])
        if len(components) != 2:
            return None, "missing_components"
        masks = []
        for source in components:
            verdict = verify_pdb(worker, source, task, oracle)
            if not verdict.semantic_failures or verdict.runtime_failures:
                return None, "components_not_independently_detected"
            hidden = verdict.details[len(oracle.public_cases) :]
            masks.append({index for index, passed in enumerate(hidden) if not passed})
        composite = {
            index
            for index, passed in enumerate(original.details[len(oracle.public_cases) :])
            if not passed
        }
        unique = [(masks[0] - masks[1]) & composite, (masks[1] - masks[0]) & composite]
        if not all(unique):
            return None, "components_not_independently_detected"
        result["diagnostics"] = {"component_hidden_case_indices": [sorted(mask) for mask in unique]}
    return result, "accepted"


def qualify(output: Path) -> None:
    if (
        not os.getenv("SLURM_JOB_ID")
        or not os.getenv("SELFPLAY_WORKER_TOKEN")
        or os.getenv("SELFPLAY_ALLOCATED_GPU_COUNT", "0") != "0"
    ):
        raise RuntimeError("Fresh cohort qualification requires an isolated CPU allocation")
    signal.signal(signal.SIGTERM, lambda *_: None)
    signal.signal(signal.SIGUSR1, lambda *_: None)
    inputs = output / "candidates.json.gz"
    manifest = read_json(output / "manifest.json")
    checksum = file_hash(inputs)
    if (
        digest(manifest["identity"]) != manifest["identity_sha256"]
        or checksum != manifest["identity"]["candidate_sha256"]
    ):
        raise ValueError("Cohort candidate freeze differs")
    if (output / "complete.json").is_file():
        return
    with gzip.open(inputs, "rt") as stream:
        candidates = json.load(stream)
    cfg = Task21Control.read(Path("/workspace/configs/task21-main.json"))
    worker = SandboxBackend(
        cfg.sandbox.model_copy(update={"remote_url": os.environ["SELFPLAY_WORKER_URL"]})
    )
    worker.preflight()
    accepted: dict[str, list[dict]] = {split: [] for split in TARGETS}
    used: set[str] = set()
    counts: Counter[str] = Counter()
    with sqlite3.connect(output / "qualification.sqlite") as conn:
        conn.execute("CREATE TABLE IF NOT EXISTS verdict (key TEXT PRIMARY KEY, payload TEXT)")
        for split, target in TARGETS.items():
            pool = {"fresh_cross_source": "cross", "fresh_multiple": "multiple"}.get(
                split, "single"
            )
            for family in candidates["order"][split]:
                if len(accepted[split]) >= target:
                    break
                if family in used:
                    counts[f"{split}:family_reserved"] += 1
                    continue
                rows = candidates["pools"][pool].get(family) or candidates["pools"]["cross"][family]
                for raw in rows:
                    row = (
                        raw | {"oracle": raw["oracle"] | candidates["fixtures"][raw["fixture"]]}
                        if "fixture" in raw
                        else raw
                    )
                    if stopped():
                        return
                    key = digest([checksum, worker.identity(), split, family, raw])
                    cached = conn.execute(
                        "SELECT payload FROM verdict WHERE key = ?", (key,)
                    ).fetchone()
                    if cached is None:
                        result, reason = accepted_case(worker, row, split)
                        conn.execute(
                            "INSERT INTO verdict VALUES (?, ?)", (key, json.dumps([result, reason]))
                        )
                        conn.commit()
                    else:
                        result, reason = json.loads(cached[0])
                    counts[f"{split}:{reason}"] += 1
                    if result is not None:
                        accepted[split].append(result)
                        used.add(family)
                        break
    atomic_json(
        output / "complete.json",
        {
            "schema": 1,
            "candidate_sha256": checksum,
            "worker": worker.identity(),
            "cohorts": accepted,
            "targets": TARGETS,
            "verification": dict(counts),
            "provenance": candidates["provenance"],
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", choices=("prepare", "cohort", "eval", "offline"), required=True)
    parser.add_argument("--pdb", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--historical", type=Path)
    parser.add_argument("--transfer", type=Path)
    args = parser.parse_args()
    os.umask(0o077)
    if args.stage == "prepare":
        if not all((args.pdb, args.upstream, args.historical, args.transfer)):
            parser.error("Preparation requires pinned source files and all historical bundles")
        make_candidates(args.pdb, args.upstream, args.historical, args.transfer, args.output)
    else:
        if args.output.parent != ROOT:
            raise ValueError("Expected the guarded Task 26 output directory")
        with (args.output / ".task26.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if args.stage == "cohort":
                qualify(args.output)
            else:
                from task25_evaluate import evaluate

                evaluate(args.output, offline=args.stage == "offline")


if __name__ == "__main__":
    main()
