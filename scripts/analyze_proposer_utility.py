"""Aggregate rank utility with snapshot and candidate-family uncertainty."""

from __future__ import annotations

import argparse
import math
import statistics
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata

from selfplay_opsd.core import read_json
from selfplay_opsd.seed_statistics import matched_family_effects, paired_seed_statistics
from selfplay_opsd.storage import atomic_json

SCORES = ("C", "D", "difficulty", "rl_norm", "hybrid_norm", "weighted_opsd_norm")


def value(row: dict, field: str) -> float:
    scores = row["scores"]
    if field in ("C", "D"):
        return scores[field]["reward"]
    if field == "hybrid_norm":
        return scores["D"]["candidate_norm"]
    return scores[field]


def correlation(x: np.ndarray, y: np.ndarray) -> float | None:
    if len(x) < 2 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def rank_result(rows: list[dict], field: str) -> dict:
    x, y = np.array([value(row, field) for row in rows]), np.array([row["utility"] for row in rows])
    if not len(rows):
        return {"spearman": None, "kendall_tau_b": None, "within_difficulty_spearman": None}
    rho = correlation(rankdata(x), rankdata(y))
    same = np.array([row["scores"]["successes"] for row in rows])
    xr, yr = rankdata(x), rankdata(y)
    for category in np.unique(same):
        mask = same == category
        xr[mask] -= xr[mask].mean()
        yr[mask] -= yr[mask].mean()
    by_category = []
    for category in sorted({row["category"] for row in rows}):
        mask = np.array([row["category"] == category for row in rows])
        by_category.append(
            {
                "category": category,
                "top": float(np.mean(y[mask & (x == x[mask].max())])),
                "bottom": float(np.mean(y[mask & (x == x[mask].min())])),
                "expected_random": float(np.mean(y[mask])),
            }
        )
    return {
        "spearman": rho,
        "kendall_tau_b": float(kendalltau(x, y, variant="b").statistic)
        if rho is not None
        else None,
        "within_difficulty_spearman": correlation(xr, yr),
        "top_minus_bottom": statistics.mean(row["top"] - row["bottom"] for row in by_category),
        "top_minus_random": statistics.mean(
            row["top"] - row["expected_random"] for row in by_category
        ),
        "by_category": by_category,
    }


def bootstrap(snapshots: list[list[dict]], field: str, *, draws: int = 2000) -> dict:
    # The same family resample applies to each snapshot when families recur.
    grouped = []
    families = sorted({row["family"] for rows in snapshots for row in rows})
    if not families:
        return {}
    for rows in snapshots:
        by_family = defaultdict(list)
        for row in rows:
            by_family[row["family"]].append(row)
        grouped.append(by_family)
    rng = np.random.default_rng(28001)
    metrics: dict[str, list[float]] = defaultdict(list)
    for _ in range(draws):
        picked = rng.choice(len(snapshots), len(snapshots), replace=True)
        cats = rng.choice(families, len(families), replace=True)
        subsamples = [
            [row for family in cats for row in grouped[snapshot][family]] for snapshot in picked
        ]
        results = [rank_result(rows, field) for rows in subsamples if rows]
        for key in (
            "spearman",
            "within_difficulty_spearman",
            "top_minus_bottom",
            "top_minus_random",
        ):
            values = [result[key] for result in results if result[key] is not None]
            if values:
                metrics[key].append(statistics.mean(values))
    return {
        key: {"ci95": np.quantile(values, [0.025, 0.975]).tolist(), "valid_draws": len(values)}
        for key, values in metrics.items()
    }


def verifier_effects(records: list[dict]) -> list[dict]:
    comparisons = (
        ("C-top", "random"),
        ("D-top", "random"),
        ("D-top", "C-top"),
        ("C-top", "C-bottom"),
        ("D-top", "D-bottom"),
        ("D-top", "untouched"),
    )
    out = []
    for after, before in comparisons:
        seeds = {}
        for item in records:
            left, right = item["rows"][after], item["rows"][before]
            seeds[item["identity"]["seed"]] = matched_family_effects(
                {(r["task"], "28001"): r for r in left},
                {(r["task"], "28001"): r for r in right},
                "success",
            )
        if seeds:
            out.append({"after": after, "before": before, **paired_seed_statistics(seeds)})
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("runs/task28"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    complete = [read_json(path) for path in sorted(args.input.glob("*/complete-utility.json"))]
    verifier = [read_json(path) for path in sorted(args.input.glob("*/complete-verifier.json"))]
    cells, candidates = [], []
    for item in complete:
        rows = item["candidates"]
        threshold = max(1e-6, item["controls"]["no_update_max_abs"])
        cells.append(
            {
                "seed": item["identity"]["seed"],
                "exposure": item["identity"]["exposure"],
                "probe_count": item["probe_count"],
                "counts": item["category_coverage"],
                "no_update_drift": item["controls"]["no_update_drift"],
                "zero_adam_utility": item["controls"]["zero_adam_utility"],
                "scores": {field: rank_result(rows, field) for field in SCORES},
            }
        )
        for row in rows:
            if not math.isfinite(row["utility"]):
                raise ValueError("Nonfinite realized candidate learning effect")
            candidates.append(
                {
                    "seed": item["identity"]["seed"],
                    "exposure": item["identity"]["exposure"],
                    "category": row["category"],
                    "utility": row["utility"],
                    "reference_utility": row["reference_utility"],
                    "C": value(row, "C"),
                    "D": value(row, "D"),
                    "C_near_zero": row["scores"]["C"]["near_zero"],
                    "D_near_zero": row["scores"]["D"]["near_zero"],
                    "utility_sign": "positive"
                    if row["utility"] > threshold
                    else "negative"
                    if row["utility"] < -threshold
                    else "negligible",
                }
            )
    atomic_json(
        args.output,
        {
            "snapshots": cells,
            "candidates": candidates,
            "family_snapshot_bootstrap": {
                field: bootstrap([item["candidates"] for item in complete], field)
                for field in SCORES
            },
            "verified_repair_contrasts": verifier_effects(verifier),
        },
    )


if __name__ == "__main__":
    main()
