"""Combine completed panel slices and compare methods on paired seeds and tasks."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

from selfplay_opsd.core import digest, read_json


def load_cells(paths: list[Path]) -> dict:
    cells: dict = {}
    expected_protocol = None
    for path in paths:
        frozen = read_json(path / "frozen.json")
        report = read_json(path / "diagnostics.json")
        rows = report["rows"]
        if (
            report["identity"] != digest(frozen)
            or not 0 <= frozen["start"] < frozen["stop"] <= 200
            or not 0 < len(rows) <= len(frozen["tasks"])
            or len(frozen["tasks"]) != frozen["stop"] - frozen["start"]
            or [row["task"] for row in rows] != frozen["tasks"][: len(rows)]
            or report["completed"] is not (len(rows) == len(frozen["tasks"]))
            or any(not isinstance(row["success"], bool) for row in rows)
        ):
            raise ValueError(f"Incomplete or mismatched panel slice at {path}")
        identity = frozen["identity"]
        protocol = {
            name: identity[name]
            for name in (
                "panel_sha256",
                "qualification_sha256",
                "budget",
                "inference_seed",
                "runtime",
                "source_sha256",
            )
        }
        if "online_protocol_sha256" in identity:
            if identity["checkpoint_episodes"] != 512 or not identity.get("checkpoint_sha256"):
                raise ValueError("The online evaluation requires a verified 512-episode endpoint")
            protocol["online_protocol_sha256"] = identity["online_protocol_sha256"]
        if expected_protocol is None:
            expected_protocol = protocol
        elif expected_protocol != protocol:
            raise ValueError("Panel cells use different evaluation protocols")
        key = identity["method"], identity["training_seed"]
        cell = cells.setdefault(key, {"identity": identity, "rows": {}})
        if cell["identity"] != identity:
            raise ValueError("A method and seed use more than one checkpoint")
        for offset, row in enumerate(rows, start=frozen["start"]):
            if offset in cell["rows"]:
                raise ValueError("Panel slices overlap")
            cell["rows"][offset] = row
    expected_tasks = None
    ordered = {}
    for key, cell in cells.items():
        if cell["rows"].keys() != set(range(200)):
            raise ValueError(f"Panel coverage is incomplete for {key}")
        rows = [cell["rows"][i] for i in range(200)]
        tasks = [(row["task"], row["family"], row["source"], row["seed"]) for row in rows]
        if len({row[0] for row in tasks}) != 200 or len({row[1] for row in tasks}) != 200:
            raise ValueError("Panel coverage includes duplicate tasks or families")
        if expected_tasks is None:
            expected_tasks = tasks
        elif tasks != expected_tasks:
            raise ValueError("Task, family, source, or inference seed differs across cells")
        ordered[key] = rows
    return ordered


def compare(cells: dict, left: str, right: str) -> dict:
    left_seeds = {seed for method, seed in cells if method == left}
    right_seeds = {seed for method, seed in cells if method == right}
    if not left_seeds or left_seeds != right_seeds:
        raise ValueError("Compared methods must have the same training seeds")
    seeds = sorted(left_seeds)
    differences = np.asarray(
        [
            [
                float(a["success"]) - float(b["success"])
                for a, b in zip(cells[left, seed], cells[right, seed], strict=True)
            ]
            for seed in seeds
        ]
    )
    n_seeds, n_tasks = differences.shape
    seed_means = differences.mean(axis=1)
    mean = float(seed_means.mean())
    seed_interval = None
    if n_seeds > 1:
        half = float(t.ppf(0.975, n_seeds - 1) * seed_means.std(ddof=1) / np.sqrt(n_seeds))
        seed_interval = [mean - half, mean + half]
    rng = np.random.default_rng(36002)
    families = rng.integers(n_tasks, size=(10000, n_tasks))
    within = np.quantile(differences[:, families].mean(axis=2), [0.025, 0.975], axis=1).T
    crossed = None
    if n_seeds > 1:
        training = rng.integers(n_seeds, size=(10000, n_seeds))
        crossed_means = differences[training[:, :, None], families[:, None, :]].mean(axis=(1, 2))
        crossed = np.quantile(crossed_means, [0.025, 0.975]).tolist()
    by_source = defaultdict(list)
    for i, row in enumerate(cells[left, seeds[0]]):
        by_source[row["source"]].append(i)
    return {
        "left": left,
        "right": right,
        "mean": mean,
        "difference_pp": 100 * mean,
        "practical_threshold_pp": 5,
        "training_seeds": seeds,
        "seed_t_interval": seed_interval,
        "crossed_bootstrap_sensitivity": crossed,
        "by_seed": {
            str(seed): {
                "difference": float(seed_means[i]),
                "difference_pp": 100 * float(seed_means[i]),
                "both_verified": sum(
                    a["success"] and b["success"]
                    for a, b in zip(cells[left, seed], cells[right, seed], strict=True)
                ),
                "left_only": int((differences[i] == 1).sum()),
                "right_only": int((differences[i] == -1).sum()),
                "conditional_family_interval": within[i].tolist(),
            }
            for i, seed in enumerate(seeds)
        },
        "by_source": {
            source: {
                "families": len(indices),
                "attempts_per_arm": len(indices) * len(seeds),
                "verified": {
                    method: sum(
                        cells[method, seed][i]["success"] for i in indices for seed in seeds
                    )
                    for method in (left, right)
                },
                "difference": float(differences[:, indices].mean()),
            }
            for source, indices in sorted(by_source.items())
        },
    }


def verified_ledger_paths(root: Path, seeds: list[int]) -> list[Path]:
    from continue_panel import verify_history

    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate training seed")
    jobs = read_json(root / "panel-dispatch.json")
    paths = []
    for seed in seeds:
        records = [job for job in jobs if job["expected"]["training_seed"] == seed]
        coverage = verify_history(root, records, seed)
        if len(coverage) != 2 or any(offsets != set(range(200)) for offsets in coverage.values()):
            raise ValueError(f"Both 200-attempt panel arms are required for seed {seed}")
        paths.extend(
            Path(job["result"]["path"])
            for job in records
            if not job["result"].get("bootstrap_failed")
        )
    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--slice", type=Path, action="append")
    inputs.add_argument("--ledger-root", type=Path)
    parser.add_argument("--training-seeds", nargs="+", type=int, choices=range(2026, 2030))
    parser.add_argument(
        "--compare", nargs=2, action="append", required=True, metavar=("LEFT", "RIGHT")
    )
    args = parser.parse_args()
    if args.training_seeds and not args.ledger_root:
        parser.error("--training-seeds requires --ledger-root")
    paths = (
        verified_ledger_paths(
            args.ledger_root.resolve(), args.training_seeds or list(range(2026, 2030))
        )
        if args.ledger_root
        else args.slice
    )
    cells = load_cells(paths)
    scores = []
    for (method, seed), rows in sorted(cells.items()):
        scores.append(
            {
                "method": method,
                "seed": seed,
                "attempts": len(rows),
                "verified": sum(row["success"] for row in rows),
                "tokens": sum(row["tokens"] for row in rows),
                "inference_seconds": sum(row["wall_seconds"] for row in rows),
                "attempts_with_invalid_calls": sum(row["invalid_calls"] > 0 for row in rows),
                "attempts_with_truncated_thinking": sum(row["truncated_thinking"] for row in rows),
                "accepted_edits": sum(row["accepted_edits"] for row in rows),
                "changed_locations_outside_reference": sum(
                    row["changed_locations_outside_reference"] for row in rows
                ),
                "failures": dict(Counter(row["failure"] for row in rows if not row["success"])),
                "task_latency_seconds_p50_p95": np.quantile(
                    [row["wall_seconds"] for row in rows], [0.5, 0.95]
                ).tolist(),
                "timings": {
                    key: sum(row["timings"][key] for row in rows)
                    for key in ("generation", "tool", "verifier")
                },
                "generation_tokens_per_second": sum(row["tokens"] for row in rows)
                / sum(row["timings"]["generation"] for row in rows),
                "terminations": dict(Counter(row["termination"] for row in rows)),
                "verifier_status": dict(Counter(row["verifier_status"] for row in rows)),
            }
        )
    print(
        json.dumps(
            {"scores": scores, "comparisons": [compare(cells, *pair) for pair in args.compare]},
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
