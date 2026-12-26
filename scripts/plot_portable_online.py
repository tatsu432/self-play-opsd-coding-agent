"""Plot verified online learning curves and the independent panel endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

COLORS = {"B": "#285b86", "UG": "#af561c"}
LABELS = {"B": "Gated", "UG": "Norm-matched ungated"}


def plot(training: Path, evaluation: Path | None, output: Path) -> None:
    curves = json.loads(training.read_text())
    seeds = sorted({c["seed"] for c in curves})
    result = json.loads(evaluation.read_text()) if evaluation else None
    expected = {(method, seed) for method in COLORS for seed in seeds}
    if (
        not seeds
        or not set(seeds) <= set(range(2026, 2030))
        or len(curves) != len(expected)
        or {(c["arm"], c["seed"]) for c in curves} != expected
        or (
            result
            and (
                len(result["scores"]) != len(expected)
                or {(r["method"], r["seed"]) for r in result["scores"]} != expected
            )
        )
    ):
        raise ValueError("Plotting requires a completed pair for each requested seed")

    figure, axes = plt.subplots(1, 2, figsize=(10.8, 4), layout="constrained")
    seen: set[str] = set()
    for curve in curves:
        arm, points = curve["arm"], curve["learning_curve"]
        attempts, repairs = 0, 0
        x, y = [], []
        for row in points:
            attempts += row["batch_attempts"]
            repairs += row["verified_training"]
            if attempts:
                x.append(row["episodes"])
                y.append(repairs / attempts)
        if attempts != 448 or not x or x[-1] != 512:
            raise ValueError("Training curve does not cover the entire portable continuation")
        axes[0].plot(
            x, y, color=COLORS[arm], alpha=0.65, label=LABELS[arm] if arm not in seen else None
        )
        seen.add(arm)
    axes[0].set(
        title="Training trajectories",
        xlabel="Total attempted episodes",
        ylabel="Cumulative verified fraction since episode 64",
        xlim=(64, 512),
        ylim=(0, 1),
    )
    axes[0].legend(frameon=False)
    if result is None:
        for curve in curves:
            arm = curve["arm"]
            points = curve["learning_curve"]
            axes[1].plot(
                [r["episodes"] for r in points],
                [sum(r["seconds"] for r in points[: k + 1]) / 3600 for k in range(len(points))],
                color=COLORS[arm],
                marker=".",
                linewidth=1.7,
            )
        axes[1].set(
            title="Committed update time",
            xlabel="Total attempted episodes",
            ylabel="Cumulative hours since episode 64",
            xlim=(64, 512),
            ylim=(0, None),
        )
    else:
        for row in result["scores"]:
            if row["attempts"] != 200:
                raise ValueError("The independent panel requires all 200 task attempts")
            arm = row["method"]
            offset = -0.08 if arm == "B" else 0.08
            axes[1].scatter(row["seed"] + offset, row["verified"] / 200, color=COLORS[arm])
        for seed in seeds:
            pair = {r["method"]: r["verified"] / 200 for r in result["scores"] if r["seed"] == seed}
            axes[1].plot(
                [seed - 0.08, seed + 0.08], [pair["B"], pair["UG"]], color="#92989d", linewidth=0.8
            )
        axes[1].set(
            title="Independent panel",
            xlabel="Training seed",
            ylabel="Verified repairs out of 200 (fraction)",
            xticks=seeds,
            xlim=(min(seeds) - 0.4, max(seeds) + 0.4),
            ylim=(0, 1),
        )
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color="#e4e7e9", linewidth=0.7)
        axis.set_axisbelow(True)
    figure.suptitle("Training seed " + ", ".join(map(str, seeds)))
    figure.savefig(output, dpi=180)
    plt.close(figure)


def plot_effects(evaluation: Path, output: Path) -> None:
    """Show how the paired intervals relate to the prespecified practical range."""
    result = json.loads(evaluation.read_text())
    (comparison,) = [
        row for row in result["comparisons"] if (row["left"], row["right"]) == ("B", "UG")
    ]
    seeds = sorted(comparison["by_seed"], key=int)
    intervals = [
        (
            f"Seed {seed} · families",
            comparison["by_seed"][seed]["difference_pp"],
            comparison["by_seed"][seed]["conditional_family_interval"],
            COLORS["B"],
        )
        for seed in seeds
    ]
    for name, key in (
        ("Across seeds · Student t", "seed_t_interval"),
        ("Crossed seed–family bootstrap", "crossed_bootstrap_sensitivity"),
    ):
        if comparison[key] is not None:
            intervals.append((name, comparison["difference_pp"], comparison[key], "#574779"))
    if not intervals:
        raise ValueError("No verified endpoint contrasts")
    threshold = comparison["practical_threshold_pp"]
    figure, axis = plt.subplots(
        figsize=(8.8, max(2.8, 0.48 * len(intervals) + 1.6)), layout="constrained"
    )
    axis.axvspan(-threshold, threshold, color="#e7edf2", zorder=0)
    axis.axvline(0, color="#7d8992", lw=1, linestyle="--", zorder=1)
    for y, (_, mean, (low, high), color) in enumerate(intervals):
        axis.hlines(y, 100 * low, 100 * high, color=color, lw=2)
        axis.scatter(mean, y, color=color, s=28, zorder=3)
    axis.set_yticks(range(len(intervals)), [row[0] for row in intervals])
    axis.invert_yaxis()
    lo = min(-threshold, min(100 * row[2][0] for row in intervals))
    hi = max(threshold, max(100 * row[2][1] for row in intervals))
    padding = max(1, (hi - lo) * 0.1)
    axis.set(
        xlim=(lo - padding, hi + padding),
        xlabel="B minus UG verified repair rate (percentage points)",
        title=f"Paired effects with 95% intervals and a ±{threshold:g}-point practical range",
    )
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(axis="y", length=0)
    figure.savefig(output, dpi=180)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training", type=Path)
    parser.add_argument("evaluation", type=Path, nargs="?")
    parser.add_argument("output", type=Path)
    parser.add_argument("--effects-output", type=Path)
    args = parser.parse_args()
    if args.effects_output and not args.evaluation:
        parser.error("Paired intervals require verified panel results")
    plot(args.training, args.evaluation, args.output)
    if args.effects_output:
        plot_effects(args.evaluation, args.effects_output)


if __name__ == "__main__":
    main()
