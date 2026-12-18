"""Run a small, development-only verifier check on pinned TACO source problems."""

from __future__ import annotations

import argparse
import ast
import json
import re
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

import pyarrow.parquet as pq
from scan_panel_sources import REVISION, SHA256, SIZE, download

from selfplay_opsd.codec import decode, encode
from selfplay_opsd.config import SandboxConfig
from selfplay_opsd.core import Case, TaskSpec, digest
from selfplay_opsd.mutations import make_patch, normalized_family
from selfplay_opsd.pdb_verifier import PROTOCOL, PdbOracle, verify_pdb
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import atomic_json, file_hash
from selfplay_opsd.structured_mutations import mutate_source, sites
from selfplay_opsd.task21 import PdbRepository

DOMAINS = {"codechef": "codechef.com", "hackerrank": "hackerrank.com"}


def statement_key(text: str) -> str:
    return digest(re.findall(r"\w+", text.casefold()))


def candidate_rows(shard: Path, limit: int, skip: int = 0) -> list[tuple[str, dict]]:
    if shard.stat().st_size != SIZE or file_hash(shard) != SHA256:
        raise ValueError("Unverified source shard")
    selected: dict[str, dict[str, dict]] = defaultdict(dict)
    parquet = pq.ParquetFile(shard)
    for batch in parquet.iter_batches(
        batch_size=8, columns=["source", "url", "question", "input_output", "solutions"]
    ):
        for row in batch.to_pylist():
            source = row["source"]
            if source not in DOMAINS:
                continue
            url = urlsplit(row["url"] or "")
            if not url.hostname or url.hostname.removeprefix("www.") != DOMAINS[source]:
                continue
            parent = digest([DOMAINS[source], url.path.rstrip("/")])
            pool = selected[source]
            if parent in pool:
                continue
            if len(pool) == limit:
                last = max(pool)
                if parent > last:
                    continue
                del pool[last]
            pool[parent] = row
    return [
        (parent, row)
        for name in sorted(selected)
        for parent, row in sorted(selected[name].items())[skip:]
    ]


def fixtures(raw: str) -> list[Case]:
    data = json.loads(raw or "null")
    if not isinstance(data, dict) or data.get("fn_name"):
        return []
    inputs, outputs = data.get("inputs"), data.get("outputs")
    if not isinstance(inputs, list) or not isinstance(outputs, list) or len(inputs) != len(outputs):
        return []
    cases = {}
    ambiguous = set()
    for stdin, expected in zip(inputs, outputs, strict=True):
        if isinstance(expected, list) and len(expected) == 1:
            expected = expected[0]
        if not isinstance(stdin, str) or not isinstance(expected, str):
            continue
        if len(stdin.encode()) + len(expected.encode()) > 8192:
            continue
        key = stdin.rstrip("\n")
        if key in cases and cases[key].expected != encode(expected):
            ambiguous.add(key)
        cases[key] = Case(args=encode([stdin]), expected=encode(expected))
    return [cases[k] for k in sorted(cases.keys() - ambiguous, key=digest)[:24]]


def references(raw: str, excluded: set[str]) -> list[str]:
    candidates = json.loads(raw or "null")
    if not isinstance(candidates, list):
        return []
    distinct = {}
    for text in candidates[:5]:
        if not isinstance(text, str) or len(text.encode()) > 32_768:
            continue
        try:
            source = ast.unparse(ast.parse(text)) + "\n"
            family = normalized_family(source)
        except (SyntaxError, ValueError, RecursionError):
            continue
        if family not in excluded:
            distinct.setdefault(family, source)
    return list(distinct.values())


def trial(
    sandbox,
    parent,
    row,
    previous_statements,
    previous_families,
    save_witness=None,
    *,
    dataset="taco",
    revision=REVISION,
    fixture_splits=None,
):
    prompt = row["question"]
    if not isinstance(prompt, str) or len(prompt.encode()) > 12_000:
        return "unsupported_statement"
    if statement_key(prompt) in previous_statements:
        return "historical_statement_match"
    if fixture_splits is None:
        cases = fixtures(row["input_output"])
        public, hidden = cases[:2], cases[2:]
    else:
        public, hidden = fixture_splits
        cases = public + hidden
    if not public or len(hidden) < 3 or len(cases) < 5:
        return "insufficient_distinct_exact_io"
    source_options = references(row["solutions"], previous_families)
    if len(source_options) < 2:
        return "insufficient_distinct_references"
    task = TaskSpec(
        task_id=parent[:24],
        parent_id=parent,
        split="development_feasibility",
        specification=prompt,
        initial_source=source_options[0],
        entry_point="invoke",
        public_tests="",
        protocol_version=PROTOCOL,
        source_hash=digest(source_options[0]),
        mutation_seed=0,
    )
    oracle = PdbOracle(
        task_id=task.task_id,
        correct_source=source_options[0],
        inverse_patch="",
        public_cases=public,
        hidden_cases=hidden,
        handler="lcb_stdio",
        provenance={"family_id": parent, "source": row["source"], "revision": revision},
    )
    good = [source for source in source_options if verify_pdb(sandbox, source, task, oracle).passed]
    if len(good) < 2:
        return "reference_disagreement_or_runtime"
    reference = good[0]
    oracle = oracle.model_copy(update={"correct_source": reference})
    choices = [
        (item["path"], operation) for item in sites(reference) for operation in item["operations"]
    ]
    for path, operation in sorted(choices, key=lambda choice: digest([parent, choice]))[:8]:
        buggy = mutate_source(reference, path, operation)
        result = verify_pdb(sandbox, buggy, task, oracle)
        if (
            not result.runtime_failures
            and len(result.details) == len(cases)
            and not all(result.details[: len(public)])
            and not all(result.details[len(public) :])
        ):
            if save_witness is not None:
                task_id = digest([revision, parent, buggy])[:24]
                observed_task = task.model_copy(
                    update={
                        "task_id": task_id,
                        "split": "provisional_transfer",
                        "initial_source": buggy,
                        "source_hash": digest(buggy),
                        "public_tests": "\n".join(
                            f"# stdin {decode(case.args)[0]!r} -> {decode(case.expected)!r}"
                            for case in public
                        ),
                    }
                )
                observed_oracle = oracle.model_copy(
                    update={
                        "task_id": task_id,
                        "inverse_patch": make_patch(buggy, reference),
                        "provenance": oracle.provenance
                        | {
                            "source_dataset": dataset,
                            "source_url": row["url"],
                            "reference_families": [normalized_family(source) for source in good],
                            "mutation": [path, operation],
                            "witness": result.details,
                        },
                    }
                )
                save_witness(observed_task, observed_oracle)
            previous_statements.add(statement_key(prompt))
            previous_families.update(normalized_family(source) for source in good)
            return "qualified_development_witness"
    return "no_local_mutation_detected_by_both_splits"


def run(args):
    if not 0 <= args.skip_per_source < args.per_source <= 16:
        raise ValueError("The feasibility check supports up to 16 source rows per platform")
    if args.output.exists():
        raise FileExistsError(args.output)
    previous_statements, previous_families = set(), set()
    for root in args.history:
        history = PdbRepository(root)
        for split in history.partition_names():
            for task, oracle in history.tasks(split):
                previous_statements.add(statement_key(task.specification))
                previous_families.add(normalized_family(oracle.correct_source))
    sandbox = SandboxBackend(SandboxConfig(image=args.worker))
    proof = sandbox.preflight()
    if args.parquet is None:
        with tempfile.TemporaryDirectory(prefix="selfplay-panel-feasibility-") as temp:
            shard = Path(temp) / "taco.parquet"
            download(shard)
            rows = candidate_rows(shard, args.per_source, args.skip_per_source)
    else:
        rows = candidate_rows(args.parquet, args.per_source, args.skip_per_source)
    outcomes = []
    for parent, row in rows:
        status = trial(sandbox, parent, row, previous_statements, previous_families)
        outcomes.append({"source": row["source"], "parent_digest": parent, "status": status})
        print(row["source"], status, flush=True)
    atomic_json(
        args.output,
        {
            "scope": "development_feasibility",
            "revision": REVISION,
            "source_rank_start": args.skip_per_source,
            "source_rank_stop": args.per_source,
            "worker": proof["image_digest"],
            "history_bundles": [PdbRepository(p).hash for p in args.history],
            "counts": dict(Counter(row["status"] for row in outcomes)),
            "rows": outcomes,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, action="append", required=True)
    parser.add_argument("--parquet", type=Path)
    parser.add_argument("--worker", default="selfplay-worker:local")
    parser.add_argument("--per-source", type=int, default=4)
    parser.add_argument("--skip-per-source", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
