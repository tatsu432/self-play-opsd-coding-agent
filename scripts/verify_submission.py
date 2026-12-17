"""Check a private mirror restore against the frozen submission and its local receipts."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

TAG = "v0.1.0-yale-cpsc5880"
COMMIT = "01bb1f88151af79b45a295ec70f7f3781db81d9b"


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify(bundle: Path, mirror: Path, runs: Path, pdfs: list[Path]) -> dict:
    def git(*args: str) -> str:
        return subprocess.check_output(["git", "-C", str(mirror), *args], text=True).strip()

    git("fsck", "--full")
    refs = dict(line.split()[::-1] for line in git("show-ref").splitlines())
    archived = dict(
        line.split()[::-1]
        for line in git("bundle", "list-heads", str(bundle.resolve())).splitlines()
    )
    for oid in set(archived.values()):
        git("cat-file", "-e", oid)
    archived = {key: oid for key, oid in archived.items() if key.startswith("refs/")}
    if (
        refs != archived
        or git("rev-parse", f"{TAG}^{{commit}}") != COMMIT
        or git("cat-file", "-t", TAG) != "tag"
    ):
        raise ValueError("Incomplete mirror or wrong submission tag")
    jobs = {}
    records = {}
    for number in range(25, 29):
        root = runs / f"task{number}"
        for job in json.loads((root / "accounting.json").read_text()):
            if job["job"] in jobs:
                raise ValueError("Duplicate physical allocation")
            jobs[job["job"]] = job | {"task": number}
        for path in sorted(root.rglob("*.json")):
            if path.is_symlink():
                raise ValueError("Unresolved link in evidence")
            row = {"sha256": sha(path), "bytes": path.stat().st_size}
            if path.name in {"manifest.json", "endpoint-verified.json", "complete-main.json"}:
                row["identity"] = json.loads(path.read_text()).get("identity")
            records[str(path.relative_to(runs))] = row
    commits = sorted({j["commit"] for j in jobs.values()})
    for commit in commits:
        git("merge-base", "--is-ancestor", commit, COMMIT)
    seconds = sum(j["gpu_seconds"] for j in jobs.values())
    if len(jobs) != 162 or seconds != 1554706:
        raise ValueError("Accounting differs from course closure")
    return {
        "submission": COMMIT,
        "refs": refs,
        "bundle_sha256": sha(bundle),
        "execution": commits,
        "jobs": jobs,
        "h200_seconds": seconds,
        "records": records,
        "pdf_candidates": {p.name: sha(p) for p in pdfs},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("bundle", "mirror", "runs", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("pdfs", type=Path, nargs="*")
    args = parser.parse_args()
    result = verify(args.bundle, args.mirror, args.runs, args.pdfs)
    with args.output.open("x") as f:
        json.dump(result, f, sort_keys=True, indent=2)
    print(
        len(result["refs"]),
        "refs,",
        len(result["records"]),
        "records,",
        len(result["jobs"]),
        "allocations",
    )
