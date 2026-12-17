"""Recount proposal-group candidates from verified Task 22 and replication batches."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def recount(batch: dict):
    counts: dict[int, Counter] = {k: Counter() for k in range(5)}
    for group in batch["proposals"]:
        unique = {
            r["task"]: r["alignment"]["paired"]
            for r in group
            if r["task"] and r["alignment"] and "paired" in r["alignment"]
        }
        for task, row in unique.items():
            repairs = batch["repairs"][task]
            n = sum(r["success"] for r in repairs)
            if len(repairs) != 4 or n != row["successes"] or row["rollouts"] != 4:
                raise ValueError("Paired reward and behavior disagree")
            stats = counts[n]
            stats.update(
                groups=1,
                C_near_zero=int(row["C"]["near_zero"]),
                D_near_zero=int(row["D"]["near_zero"]),
                exact_zero=int(row["rl_norm"] == 0),
                truncated=sum(r["failure"] == "truncation" for r in repairs),
            )
            if row["C"]["candidate_norm"] != row["rl_norm"]:
                raise ValueError("Recorded RL norm mismatch")
    return counts


def audit(inventory: Path, local: Path, replication: Path | None = None):
    files = {r["path"]: r for r in map(json.loads, inventory.open())}
    # Old downloads are organized by controller ID. Restores use original run paths.
    data = {}
    if replication is not None:
        for f in sorted(local.glob("*/batches/*.json")):
            if not f.stem.isdigit():
                continue
            record = f.parents[1] / "iterations" / f.name
            if not record.is_file():
                continue
            identity = json.loads(record.read_text())["identity"]
            if "task22-" not in identity["study"]:
                continue
            payload = f.read_bytes()
            sha = hashlib.sha256(payload).hexdigest()
            if sha != json.loads(record.read_text())["batch"]["sha256"]:
                raise ValueError("Local batch corrupted")
            data.setdefault(sha, f)
    grouped = {}
    seen = set()
    for name, info in files.items():
        if "/batches/" not in name or not name.endswith(".json"):
            continue
        arm = Path(name).parts[2]
        if "task22-" in name and arm.startswith(("C-seed", "D-seed")):
            path = local / name if replication is None else data[info["sha256"]]
        elif replication is None and "task25-v1/" in name and arm in ("C-seed2028", "D-seed2028"):
            path = local / name
        else:
            continue
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != info["sha256"]:
            raise ValueError("Restored batch mismatch")
        grouped.setdefault(arm, []).append(recount(json.loads(payload)))
        seen.add(name)
    if replication is not None:
        for row in map(json.loads, replication.open()):
            name = row["path"]
            if files[name]["sha256"] != row["sha256"] or name in seen:
                raise ValueError("Unverified or duplicate batch")
            seen.add(name)
            arm = Path(name).parts[2]
            if arm in ("C-seed2028", "D-seed2028"):
                grouped.setdefault(arm, []).append(recount(row))
    required = {
        p
        for p in files
        if "task25-v1/" in p
        and "/batches/" in p
        and Path(p).parts[2] in ("C-seed2028", "D-seed2028")
    }
    if not required or not required <= seen:
        raise ValueError("Missing extended batches")
    return {
        arm: {n: dict(sum((g[n] for g in groups), Counter())) for n in range(5)}
        for arm, groups in sorted(grouped.items())
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("inventory", "local"):
        parser.add_argument(field, type=Path)
    parser.add_argument("replication", type=Path, nargs="?")
    args = parser.parse_args()
    print(json.dumps(audit(args.inventory, args.local, args.replication), sort_keys=True))
