"""Screen worker-qualified PDB cohorts against the earlier EvalPlus family archive."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

from stage_task24 import stage_file

from selfplay_opsd.core import read_json
from selfplay_opsd.hpc import YaleSSH
from selfplay_opsd.mutations import normalized_family
from selfplay_opsd.storage import atomic_json, file_hash


def shingles(source: str) -> set[tuple[str, ...]]:
    tokens = re.findall(r"[A-Za-z_0-9]+|[^\s\w]", source)
    return set(zip(*(tokens[index:] for index in range(6)), strict=False))


def audit(source: Path, archive: Path, output: Path) -> dict:
    if output.is_file():
        result = read_json(output)
        if result["legacy_audit"]["qualification_sha256"] != file_hash(source):
            raise ValueError("Worker qualification changed after the legacy-family audit")
        return result
    forms, checksums = set(), set()
    for manifest in sorted({*archive.glob("*/manifest.json"), *archive.glob("*/*/manifest.json")}):
        record = read_json(manifest)
        expected = record.get("parents_hash")
        if not expected or expected in checksums:
            continue
        parents = manifest.parent / "private/parents.json"
        if file_hash(parents) != expected:
            raise ValueError(f"Earlier family archive checksum differs for {manifest.parent.name}")
        for row in read_json(parents):
            try:
                forms.add(normalized_family(row["parent"]["source"]))
            except (SyntaxError, ValueError):
                continue
        checksums.add(expected)
    if not checksums:
        raise ValueError("No checked earlier benchmark family archive is available")
    fingerprints = [shingles(form) for form in forms]
    rejected = []
    receipt = read_json(source)
    cohorts = {}
    for split, rows in receipt["cohorts"].items():
        selected = []
        for row in rows:
            form = normalized_family(row["oracle"]["correct_source"])
            target = shingles(form)
            near = len(target) >= 24 and any(
                min(len(target), len(previous)) >= 0.90 * max(len(target), len(previous))
                and len(target & previous)
                >= 0.90 * (len(target) + len(previous) - len(target & previous))
                for previous in fingerprints
            )
            if form in forms or near:
                rejected.append(
                    {
                        "split": split,
                        "task": row["task"]["task_id"],
                        "reason": "legacy_structural_family",
                    }
                )
            else:
                selected.append(row)
        cohorts[split] = selected
    result = receipt | {
        "cohorts": cohorts,
        "legacy_audit": {
            "qualification_sha256": file_hash(source),
            "parent_storage_sha256": sorted(checksums),
            "normalized_legacy_programs": len(forms),
            "rejections": rejected,
            "semantic_overlap_limit": "Structural screening cannot establish semantic independence.",
        },
    }
    atomic_json(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qualification", type=Path, required=True)
    parser.add_argument("--historical-data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", action="store_true")
    args = parser.parse_args()
    result = audit(args.qualification, args.historical_data, args.output)
    if args.stage:
        if args.output.name != "audited.json":
            parser.error("Remote evaluator uses the frozen audited.json filename")
        remote = YaleSSH()
        context = remote.call("context")
        workspace = (
            f"{context['storage']['project']['project_cpsc4880']}/selfplay-opsd-{context['user']}"
        )
        stage_file(remote, args.output, f"{workspace}/runs/repair-selfplay-2026-task26-v1/cohorts")
    print({split: len(rows) for split, rows in result["cohorts"].items()})


if __name__ == "__main__":
    main()
