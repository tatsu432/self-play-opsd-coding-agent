"""Audit qualified repair tasks before freezing the independent evaluation panel."""

import argparse
import math
import os
import re
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
from scipy.sparse import csr_matrix
from task26_experiment import historical_rows

from selfplay_opsd.codec import decode
from selfplay_opsd.core import TaskSpec, digest, read_json
from selfplay_opsd.mutations import normalized_family
from selfplay_opsd.pdb_verifier import PdbOracle
from selfplay_opsd.storage import atomic_json, file_hash

CANDIDATE_BATCHES = (
    "independent-panel-candidates-v1",
    "independent-panel-candidates-v2",
    "independent-panel-code-contests-v1",
)

SOURCE_TOTALS = {"codechef": 93, "hackerrank": 12, "codeforces": 95}
SELECTION_SEED = 20261218
OVERLAP_THRESHOLD = 0.35


def words(text):
    return re.findall(r"\w+", text.casefold())


def grams(tokens, n):
    return zip(*(tokens[i:] for i in range(n)), strict=False)


def screen(root: Path, historical) -> dict:
    history = {
        (task.parent_id, digest(words(task.specification))): task.specification
        for task, _ in historical
    }
    family_seen = {normalized_family(oracle.correct_source) for _, oracle in historical}
    fixture_seen = {
        digest(oracle.model_dump(mode="json")["hidden_cases"]) for _, oracle in historical
    }
    candidates = {}
    excluded = []

    for directory in CANDIDATE_BATCHES:
        source = root / directory
        assert (source / "manifest.json").is_file()
        for path in sorted((source / "witnesses").glob("*.json")):
            witness = read_json(path)
            for record in witness["record"]:
                task, oracle = record["task"], record["oracle"]
                provenance = oracle["provenance"]
                parent = task["parent_id"]
                normalized_refs = set(provenance["reference_families"])
                fixture = digest(oracle["hidden_cases"])
                if parent in candidates or normalized_refs & family_seen or fixture in fixture_seen:
                    excluded.append(
                        dict(parent=parent, reason="exact_reference_family_or_fixture_match")
                    )
                    continue
                family_seen.update(normalized_refs)
                fixture_seen.add(fixture)
                url = urlsplit(provenance["source_url"])
                candidates[parent] = (
                    witness["source"],
                    url.hostname,
                    url.path,
                    task["specification"],
                    path,
                )

    texts = list(history.values()) + [data[3] for data in candidates.values()]
    tokenized = [words(text) for text in texts]
    terms = [Counter(grams(row, 2)) for row in tokenized]
    frequency = Counter(term for document in terms for term in document)
    features = {key: i for i, key in enumerate(frequency)}
    data, cols, indptr = [], [], [0]
    for doc in terms:
        for term, count in doc.items():
            cols.append(features[term])
            data.append((1 + math.log(count)) * math.log1p(len(texts) / frequency[term]))
        indptr.append(len(data))
    matrix = csr_matrix((data, cols, indptr), shape=(len(texts), len(features)))
    norms = np.sqrt(matrix.multiply(matrix).sum(axis=1)).A1
    normalized = matrix.multiply((1 / np.maximum(norms, 1e-12))[:, None]).tocsr()
    similarities = (normalized @ normalized.T).toarray()
    np.fill_diagonal(similarities, -1)
    shingles = [set(grams(row, 5)) for row in tokenized]
    keys = [parent for parent, _ in history] + list(candidates)
    report = []
    for pos, (parent, data) in enumerate(candidates.items(), start=len(history)):
        close = np.argsort(similarities[pos])[-4:][::-1]
        notes = []
        for idx in close:
            s1, s2 = shingles[pos], shingles[idx]
            notes.append(
                dict(
                    parent=keys[idx],
                    historical=bool(idx < len(history)),
                    cosine_2gram=float(similarities[pos, idx]),
                    jaccard_5gram=len(s1 & s2) / max(1, len(s1 | s2)),
                )
            )
        report.append(
            dict(
                parent=parent,
                source=data[0],
                host=data[1],
                path=data[2],
                evidence=str(data[4].relative_to(root)),
                nearby=notes,
            )
        )
    return dict(
        scope="exact_source_and_lexical_overlap_review",
        sources={name: file_hash(root / name / "manifest.json") for name in CANDIDATE_BATCHES},
        historical_parents=len({parent for parent, _ in history}),
        historical_statements=len(history),
        candidates=report,
        exact_exclusions=excluded,
    )


def freeze(root: Path, audit: dict, audit_path: Path, output: Path) -> dict:
    sources = audit["sources"]
    workers = {read_json(root / name / "manifest.json")["worker"] for name in sources}
    if len(workers) != 1:
        raise ValueError("Candidate batches must use the same verifier")
    excluded, eligible = [], []
    for row in audit["candidates"]:
        target = excluded if row["nearby"][0]["cosine_2gram"] >= OVERLAP_THRESHOLD else eligible
        target.append(row)
    chosen = []
    for source, count in SOURCE_TOTALS.items():
        pool = sorted(
            (row for row in eligible if row["source"] == source),
            key=lambda row: digest([SELECTION_SEED, row["parent"]]),
        )
        if len(pool) < count:
            raise ValueError(f"Insufficient screened candidates for {source}")
        chosen.extend(pool[:count])
    chosen.sort(key=lambda row: digest([SELECTION_SEED, row["parent"]]))
    records = []
    for row in chosen:
        path = (root / row["evidence"]).resolve()
        if not path.is_relative_to(root.resolve()):
            raise ValueError("Candidate evidence is outside the review directory")
        report = read_json(path)
        if report["parent_digest"] != row["parent"] or len(report["record"]) != 1:
            raise ValueError("Unexpected mutation witness")
        raw = report["record"][0]
        task = TaskSpec.model_validate(raw["task"]).model_copy(
            update={"split": "independent_panel_v1"}
        )
        oracle = PdbOracle.model_validate(raw["oracle"])
        public = {decode(case.args)[0].rstrip("\n") for case in oracle.public_cases}
        hidden = {decode(case.args)[0].rstrip("\n") for case in oracle.hidden_cases}
        witness = oracle.provenance["witness"]
        if (
            task.task_id != oracle.task_id
            or task.parent_id != oracle.provenance["family_id"]
            or not public
            or not hidden
            or public & hidden
            or len(witness) != len(oracle.public_cases) + len(oracle.hidden_cases)
            or all(witness[: len(oracle.public_cases)])
            or all(witness[len(oracle.public_cases) :])
        ):
            raise ValueError("Task does not have disjoint fixtures and a verified mutation")
        records.append(
            {"task": task.model_dump(mode="json"), "oracle": oracle.model_dump(mode="json")}
        )
    if len(records) != len({row["task"]["parent_id"] for row in records}):
        raise ValueError("Panel contains duplicate parents")
    identity = dict(
        version=1,
        dataset="independent_panel_v1",
        scope="project_held_out",
        source_counts=SOURCE_TOTALS,
        source_manifest_sha256=sources,
        overlap_audit_sha256=file_hash(audit_path),
        selection_seed=SELECTION_SEED,
        cosine_2gram_exclusion_threshold=OVERLAP_THRESHOLD,
        excluded_near_matches=[row["parent"] for row in excluded],
        excluded_exact_count=len(audit["exact_exclusions"]),
        available_after_screen=dict(Counter(row["source"] for row in eligible)),
        verifier_manifest=workers.pop(),
        records_sha256=digest(records),
    )
    output.mkdir(parents=True, exist_ok=False, mode=0o700)
    atomic_json(
        output / "panel.json",
        {
            "identity": identity,
            "identity_sha256": digest(identity),
            "records": records,
        },
    )
    manifest = identity | {
        "identity_sha256": digest(identity),
        "panel_sha256": file_hash(output / "panel.json"),
        "policy_evaluated": False,
    }
    atomic_json(output / "manifest.json", manifest)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="Private candidate directory")
    parser.add_argument("--history", type=Path, required=True, help="Historical PDB repository")
    parser.add_argument("--past-cohort", type=Path, required=True, help="Historical audited cohort")
    parser.add_argument("--output", type=Path, required=True, help="New private output directory")
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        raise FileExistsError(args.output)
    history = historical_rows(args.history, args.past_cohort)
    audit = screen(args.root, history)
    path = args.output.parent / f"{args.output.name}-audit.json"
    atomic_json(path, audit)
    manifest = freeze(args.root, audit, path, args.output)
    print(manifest["source_counts"])


if __name__ == "__main__":
    main()
