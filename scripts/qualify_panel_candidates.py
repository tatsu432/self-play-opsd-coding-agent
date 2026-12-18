"""Save private repair witnesses for source and overlap review before policy evaluation."""

from __future__ import annotations

import argparse
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

from check_panel_feasibility import candidate_rows, fixtures, trial
from scan_panel_sources import REVISION

from selfplay_opsd.codec import decode
from selfplay_opsd.config import SandboxConfig
from selfplay_opsd.core import digest, read_json
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import atomic_json, file_hash

APPS_REVISION = "fe70a641e71706479418ca896227adbb74fefa19"
APPS_ROOT = f"https://huggingface.co/datasets/metr-evals/apps/resolve/{APPS_REVISION}/data/"
KATTIS_HOST = "open.kattis.com"
CONTESTS_REVISION = "802411c3010cb00d1b05bad57ca77365a3c699d6"
CONTESTS_ROOT = (
    f"https://huggingface.co/datasets/deepmind/code_contests/resolve/{CONTESTS_REVISION}/data/"
)
CONTESTS_SHARDS = (
    "test-00000-of-00001-9c49eeff30aacaa8.parquet",
    "valid-00000-of-00001-5e672c5751f060d3.parquet",
)


def apps_candidates(limit: int, excluded: set[str]) -> list[tuple[str, dict]]:
    import fsspec
    import pyarrow.parquet as pq

    shards = [APPS_ROOT + f"test-{i:05d}-of-00003.parquet" for i in range(3)]
    locations: dict[str, tuple[str, int]] = {}
    for shard in shards:
        with fsspec.open(shard, block_size=1 << 20) as source:
            urls = pq.ParquetFile(source).read(columns=["url"]).column(0)
            for offset, raw in enumerate(urls.to_pylist()):
                url = urlsplit(raw or "")
                path = url.path.rstrip("/")
                if url.hostname != KATTIS_HOST or not path.startswith("/problems/"):
                    continue
                parent = digest([KATTIS_HOST, path])
                if parent not in excluded:
                    locations.setdefault(parent, (shard, offset))

    selected = sorted(locations)[:limit]
    offsets_by_shard: dict[str, dict[int, str]] = defaultdict(dict)
    for parent in selected:
        shard, offset = locations[parent]
        offsets_by_shard[shard][offset] = parent
    rows = {}
    for shard, offsets in offsets_by_shard.items():
        with fsspec.open(shard, block_size=1 << 20) as source:
            batches = pq.ParquetFile(source).iter_batches(
                batch_size=8, columns=["url", "question", "input_output", "solutions"]
            )
            start = 0
            for batch in batches:
                for offset in range(start, start + batch.num_rows):
                    if offset in offsets:
                        row = batch.slice(offset - start, 1).to_pylist()[0]
                        rows[offsets.pop(offset)] = row | {"source": "kattis"}
                if not offsets:
                    break
                start += batch.num_rows
    return [(parent, rows[parent]) for parent in selected]


def code_contests_candidates(limit: int, excluded: set[str]) -> list[tuple[str, dict]]:
    import fsspec
    import pyarrow.parquet as pq

    rows = {}
    for shard in CONTESTS_SHARDS:
        with fsspec.open(CONTESTS_ROOT + shard, block_size=1 << 20) as source:
            for batch in pq.ParquetFile(source).iter_batches(
                batch_size=8,
                columns=[
                    "description",
                    "solutions",
                    "source",
                    "cf_contest_id",
                    "cf_index",
                    "input_file",
                    "output_file",
                    "public_tests",
                    "private_tests",
                    "generated_tests",
                ],
            ):
                for row in batch.to_pylist():
                    if row["source"] != 2 or row["input_file"] or row["output_file"]:
                        continue
                    contest, problem = row["cf_contest_id"], row["cf_index"]
                    if contest <= 0 or not problem:
                        continue
                    parent = digest(["codeforces.com", f"/problemset/problem/{contest}/{problem}"])
                    if parent in excluded or parent in rows:
                        continue
                    candidates = row["solutions"]
                    python3 = [
                        code
                        for language, code in zip(
                            candidates["language"], candidates["solution"], strict=True
                        )
                        if language == 3
                    ][:5]
                    rows[parent] = {
                        "source": "codeforces",
                        "url": f"https://codeforces.com/problemset/problem/{contest}/{problem}",
                        "question": row["description"],
                        "solutions": json.dumps(python3),
                        "fixture_splits": code_contests_fixtures(row),
                    }
    return sorted(rows.items())[:limit]


def code_contests_fixtures(row: dict) -> tuple[list, list]:
    public, hidden = [], []
    seen = set()
    for field, dest in (
        ("public_tests", public),
        ("private_tests", hidden),
        ("generated_tests", hidden),
    ):
        tests = row[field]
        cases = fixtures(json.dumps({"inputs": tests["input"], "outputs": tests["output"]}))
        for case in cases:
            stdin = decode(case.args)[0].rstrip("\n")
            if stdin not in seen:
                seen.add(stdin)
                dest.append(case)
    return public[:2], hidden[:22]


def run(args: argparse.Namespace) -> None:
    # Results contain reference programs and hidden fixtures.
    os.umask(0o077)
    if not 1 <= args.per_source <= 300:
        raise ValueError("Expected a bounded count per source")
    audit = read_json(args.audit)
    if audit["version"] != 1:
        raise ValueError("Unsupported overlap-audit inputs")
    excluded = set(audit["excluded_development_parents"])
    statements = {row["statement_sha256"] for row in audit["records"]}
    families = {row["reference_ast_sha256"] for row in audit["records"]}
    cases = {row["hidden_cases_sha256"] for row in audit["records"]}
    if args.apps_kattis:
        dataset, revision = "apps", APPS_REVISION
        rows = apps_candidates(args.per_source, excluded)
    elif args.code_contests:
        dataset, revision = "code_contests", CONTESTS_REVISION
        rows = code_contests_candidates(args.per_source, excluded)
    else:
        dataset, revision = "taco", REVISION
        rows = candidate_rows(args.parquet, args.per_source + len(excluded))
    counts: Counter[str] = Counter()
    sandbox = SandboxBackend(SandboxConfig(image=args.worker))
    proof = sandbox.preflight()
    args.output.mkdir(parents=True, mode=0o700, exist_ok=False)
    (args.output / "witnesses").mkdir()

    for parent, row in rows:
        source = row["source"]
        if parent in excluded or counts[source] >= args.per_source:
            continue
        counts[source] += 1
        evidence = []

        def save(task, oracle, evidence=evidence):
            evidence.append(
                {
                    "task": task.model_dump(mode="json"),
                    "oracle": oracle.model_dump(mode="json"),
                }
            )

        status = trial(
            sandbox,
            parent,
            row,
            statements,
            families,
            save,
            dataset=dataset,
            revision=revision,
            fixture_splits=row.get("fixture_splits"),
        )
        if evidence:
            hidden_digest = digest(evidence[0]["oracle"]["hidden_cases"])
            if hidden_digest in cases:
                status = "duplicate_hidden_fixtures"
                evidence.clear()
            else:
                cases.add(hidden_digest)
        atomic_json(
            args.output / "witnesses" / f"{parent}.json",
            {"parent_digest": parent, "source": source, "status": status, "record": evidence},
        )
        print(source, status, flush=True)
    summaries = Counter(
        read_json(path)["status"] for path in (args.output / "witnesses").glob("*.json")
    )
    atomic_json(
        args.output / "manifest.json",
        {
            "scope": "provisional_verifier_qualification",
            "dataset": dataset,
            "revision": revision,
            "worker": proof["image_digest"],
            "audit_sha256": file_hash(args.audit),
            "attempts_by_source": dict(counts),
            "outcomes": dict(summaries),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--parquet", type=Path, help="Pinned local TACO shard")
    source.add_argument(
        "--apps-kattis", action="store_true", help="Stream pinned Kattis rows from APPS"
    )
    source.add_argument(
        "--code-contests",
        action="store_true",
        help="Stream pinned CodeContests test and validation rows",
    )
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=48)
    parser.add_argument("--worker", default="selfplay-worker:local")
    run(parser.parse_args())
