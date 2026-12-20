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
            or not report["completed"]
            or [row["task"] for row in rows] != frozen["tasks"]
            or len(rows) != frozen["stop"] - frozen["start"]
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
        "seed_t_interval": seed_interval,
        "crossed_bootstrap_sensitivity": crossed,
        "by_seed": {
            str(seed): {
                "difference": float(seed_means[i]),
                "left_only": int((differences[i] == 1).sum()),
                "right_only": int((differences[i] == -1).sum()),
                "conditional_family_interval": within[i].tolist(),
            }
            for i, seed in enumerate(seeds)
        },
        "by_source": {
            source: {"tasks": len(indices), "difference": float(differences[:, indices].mean())}
            for source, indices in sorted(by_source.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slice", type=Path, action="append", required=True)
    parser.add_argument(
        "--compare", nargs=2, action="append", required=True, metavar=("LEFT", "RIGHT")
    )
    args = parser.parse_args()
    cells = load_cells(args.slice)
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
