"""Read-only private inventory. Run from the project storage root on a transfer node."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
from collections import Counter
from pathlib import Path

STUDY = re.compile(r"runs/repair-selfplay-2026-task(21-pdb-prompt|2[2-8])[-\w]*/")
TRAIN = re.compile(r"(?:A|B|C|D|control|Control|Aprime)-seed20\d\d$")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def inventory(root: Path, hashes: bool):
    for base in sorted(root.glob("runs/*task2[1-8]*")):
        if base.is_symlink():
            raise ValueError("List the shared target explicitly before scanning")
        for folder, dirs, files in os.walk(base, onerror=raise_error):
            for name in sorted(files + [d for d in dirs if (Path(folder) / d).is_symlink()]):
                path = Path(folder) / name
                row = {"path": str(path.relative_to(root))}
                if path.is_symlink():
                    row["link"] = str(path.resolve())
                try:
                    stat = path.stat()
                    row.update(
                        bytes=stat.st_size,
                        inode=[stat.st_dev, stat.st_ino],
                        mtime=stat.st_mtime_ns,
                        mode=stat.st_mode,
                    )
                    if "link" not in row and path.is_file():
                        if (
                            name in {"metadata.json", "complete.json"}
                            and "checkpoints" in path.parts
                        ):
                            record = json.loads(path.read_bytes())
                            row.update(sha256=sha(path))
                            for field in ("files", "episodes", "snapshot", "identity"):
                                if field in record:
                                    row[field] = record[field]
                        elif path.parent.name == "iterations" and path.stem.isdigit():
                            record = json.loads(path.read_bytes())
                            row.update(
                                sha256=sha(path),
                                batch=record.get("batch"),
                                snapshot=record["snapshot"],
                                episodes=record["episodes"],
                            )
                        elif hashes and priority(row["path"]) == "P0":
                            row.update(sha256=sha(path))
                except OSError as exc:
                    row["error"] = str(exc)
                yield row


def raise_error(exc: OSError):
    raise exc


def priority(name: str) -> str:
    if not STUDY.match(name) or re.search(r"/(wandb|logs|cache)/|\.lock$|\.out$", name):
        return "P2"
    if re.search(
        r"/(checkpoints|iterations|batches|evaluation)/|/(complete[^/]*|manifest|allocations|control|health|telemetry)\.json$|\.sqlite$",
        name,
    ):
        return "P0"
    return "P1"


def reconcile(rows: list[dict], submission: dict) -> dict:
    files = {x["path"]: x for x in rows}
    roots = {
        str(Path(p).parents[1])
        for p in files
        if p.endswith("/iterations/000000.json")
        and STUDY.match(p)
        and TRAIN.fullmatch(Path(p).parts[2])
    }
    cells = {}
    for job, item in submission["jobs"].items():
        prefix = f"runs/repair-selfplay-2026-task{item['task']}-v1/{item['cell']}/"
        cells[job] = {
            "path": prefix,
            "allocation": prefix + "allocations.json" in files,
            "state": item["state"],
            "seconds": item["gpu_seconds"],
        }
    runs = {}
    for run in sorted(roots):
        checkpoints = {}
        batches = {}
        for key, it in files.items():
            if not key.startswith(run + "/iterations/") or not Path(key).stem.isdigit():
                continue
            step = Path(key).stem
            info = it.get("batch")
            if info:
                trace = files.get(run + "/batches/" + info["path"], {})
                batches[step] = (
                    "missing"
                    if not trace
                    else "present"
                    if not trace.get("sha256")
                    else "verified"
                    if trace["sha256"] == info["sha256"]
                    else "corrupt"
                )
            cp = f"{run}/checkpoints/{step}/"
            marker = files.get(cp + "complete.json", {})
            meta = files.get(cp + "metadata.json", {})
            state = files.get(cp + "state.pt", {})
            expected = marker.get("files", {})
            status = "unretained"
            if state or meta or marker:
                status = "incomplete"
                if (
                    state
                    and meta
                    and expected.get("state.pt")
                    and meta.get("sha256") == expected.get("metadata.json")
                    and meta.get("snapshot") == it.get("snapshot")
                ):
                    status = (
                        "present"
                        if not state.get("sha256")
                        else "verified"
                        if state["sha256"] == expected["state.pt"]
                        else "corrupt"
                    )
            checkpoints[step] = {
                "episodes": it.get("episodes"),
                "state": status,
                "marker": marker.get("sha256"),
                "expected": expected.get("state.pt"),
                "outside_yale": "unverified",
            }
        runs[run] = {"checkpoints": checkpoints, "batches": batches}
    seen = set()
    sizes = Counter()
    for x in sorted(rows, key=lambda x: priority(x["path"])):
        if "error" in x or "link" in x or not STUDY.match(x["path"]):
            continue
        p = Path(x["path"])
        digest = x.get("sha256")
        if p.name == "state.pt":
            digest = digest or files.get(str(p.with_name("complete.json")), {}).get(
                "files", {}
            ).get("state.pt")
        key = digest or tuple(x["inode"])
        if key not in seen:
            seen.add(key)
            sizes[priority(str(p))] += x["bytes"]
    return {
        "allocations": cells,
        "runs": runs,
        "estimated_unique_bytes": dict(sizes),
        "exceptions": [x for x in rows if "error" in x or "link" in x],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--hashes", action="store_true")
    parser.add_argument(
        "--submission",
        type=Path,
        help="Reconcile a JSONL inventory against a private submission receipt",
    )
    args = parser.parse_args()
    if args.submission:
        print(
            json.dumps(
                reconcile(
                    [json.loads(line) for line in args.root.open()],
                    json.loads(args.submission.read_text()),
                ),
                sort_keys=True,
            )
        )
    else:
        for row in inventory(args.root, args.hashes):
            print(json.dumps(row), flush=True)
