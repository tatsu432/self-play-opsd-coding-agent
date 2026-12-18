"""Save private TACO witnesses for source and overlap review before policy evaluation."""

from __future__ import annotations

import argparse
import os
from collections import Counter
from pathlib import Path

from check_panel_feasibility import candidate_rows, trial
from scan_panel_sources import REVISION

from selfplay_opsd.config import SandboxConfig
from selfplay_opsd.core import digest, read_json
from selfplay_opsd.sandbox import SandboxBackend
from selfplay_opsd.storage import atomic_json, file_hash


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

        status = trial(sandbox, parent, row, statements, families, save)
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
            "revision": REVISION,
            "worker": proof["image_digest"],
            "audit_sha256": file_hash(args.audit),
            "attempts_by_source": dict(counts),
            "outcomes": dict(summaries),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--per-source", type=int, default=48)
    parser.add_argument("--worker", default="selfplay-worker:local")
    run(parser.parse_args())
