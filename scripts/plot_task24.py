"""Draw editable-source PDF and PNG figures from aggregate Task 24 results."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from selfplay_opsd.core import read_json

COLOR = {"Control": "#465569", "A": "#A25234", "Aprime": "#9B6810", "B": "#08796B"}
BUDGETS = {
    "tight": "Tight",
    "original": "Original",
    "relaxed": "Per-turn\nrelaxed",
    "interactions": "More\ninteractions",
    "total": "More total",
    "generous": "Generous",
}
MARKERS = dict(zip(BUDGETS, ("x", "o", "s", "D", "^", "P"), strict=True))


def save(fig, root: Path, name: str) -> None:
    for extension in ("pdf", "png"):
        fig.savefig(root / f"{name}.{extension}", dpi=230, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def primary_cells(stats: dict) -> list[dict]:
    return [
        row
        for row in stats["cells"]
        if row["dataset"] == "primary_final"
        and row["budget"] in BUDGETS
        and row["inference_seed"] is None
        and row["method"] in COLOR
    ]


def accuracy_and_cost(stats: dict, root: Path) -> None:
    rows = primary_cells(stats)
    if not rows:
        return
    accuracy_rows = list(rows)
    covered = {(row["method"], row["training_seed"], row["budget"]) for row in rows}
    accuracy_rows.extend(
        row
        for row in stats["released_baseline"]["accuracy_by_cell"]
        if row["method"] in COLOR
        and (row["method"], row["training_seed"], row["budget"]) not in covered
    )
    budgets = [key for key in BUDGETS if any(row["budget"] == key for row in accuracy_rows)]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), sharey=True, layout="constrained")
    for seed, ax in zip((2026, 2027), axes, strict=True):
        for index, method in enumerate(COLOR):
            values = {
                row["budget"]: row["accuracy"]
                for row in accuracy_rows
                if row["method"] == method and row["training_seed"] == seed
            }
            if not values:
                continue
            ax.scatter(
                [n + (index - 1.5) * 0.11 for n, key in enumerate(budgets) if key in values],
                [100 * values[key] for key in budgets if key in values],
                color=COLOR[method],
                label=method.replace("Aprime", "A′"),
                s=42,
            )
        ax.set(
            title=f"Training seed {seed}",
            xticks=range(len(budgets)),
            xticklabels=[BUDGETS[key] for key in budgets],
            ylim=(0, 100),
            xlim=(-0.43, len(budgets) - 0.57),
        )
        ax.yaxis.set_major_formatter(PercentFormatter())
    axes[0].set_ylabel("Verified repairs")
    axes[1].legend(frameon=False, loc="upper right")
    save(fig, root, "01-accuracy-by-budget")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    for axis, metric, label in zip(
        axes,
        ("tokens", "episode_seconds"),
        ("Mean sampled tokens per attempt", "Mean measured seconds per attempt"),
        strict=True,
    ):
        eligible = [
            (row["distributions"]["all"][metric]["mean"], row)
            for row in rows
            if row["distributions"]["all"][metric]["observed"] == row["attempted"]
        ]
        for cost, row in eligible:
            if row["accuracy_ci95"]:
                lo, hi = row["accuracy_ci95"]
                axis.vlines(
                    cost, 100 * lo, 100 * hi, color=COLOR[row["method"]], linewidth=0.8, alpha=0.48
                )
            axis.scatter(
                cost,
                100 * row["accuracy"],
                color=COLOR[row["method"]],
                marker=MARKERS[row["budget"]],
                s=54,
                facecolors="none" if row["training_seed"] == 2027 else None,
            )
        for seed in (2026, 2027):
            frontier = []
            for cost, row in sorted(eligible, key=lambda point: (point[0], -point[1]["accuracy"])):
                if row["training_seed"] == seed and (
                    not frontier or row["accuracy"] > frontier[-1][1]
                ):
                    frontier.append((cost, row["accuracy"]))
            if len(frontier) >= 2:
                axis.plot(
                    [point[0] for point in frontier],
                    [100 * point[1] for point in frontier],
                    linestyle="--" if seed == 2027 else ":",
                    color="#778391",
                    alpha=0.75,
                )
        axis.set_xlabel(label)
        axis.yaxis.set_major_formatter(PercentFormatter())
    axes[0].set_ylabel("Verified repairs")
    cost_budgets = [key for key in BUDGETS if any(row["budget"] == key for row in rows)]
    budget_label = ", ".join(BUDGETS[key].replace("\n", " ").lower() for key in cost_budgets)
    fig.suptitle(
        f"Observed accuracy and inference cost · {budget_label.title()}\n"
        "Filled marks: seed 2026   |   Open marks: seed 2027",
        fontsize=11,
    )
    for method, color in COLOR.items():
        if any(row["method"] == method for row in rows):
            axes[1].scatter([], [], color=color, label=method.replace("Aprime", "A′"))
    axes[1].legend(frameon=False)
    save(fig, root, "02-accuracy-cost")


def anytime(stats: dict, root: Path) -> None:
    rows = [
        row
        for row in stats["anytime"]
        if row["dataset"] == "primary_final"
        and row["budget"] == "generous"
        and row["inference_seed"] is None
        and row["method"] in COLOR
    ]
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True, layout="constrained")
    for axis, field, label in zip(
        axes,
        ("oracle_hits", "current_repairs"),
        ("Oracle first-hit", "Current source state"),
        strict=True,
    ):
        for method in COLOR:
            for seed in (2026, 2027):
                values = sorted(
                    [
                        row
                        for row in rows
                        if row["training_seed"] == seed and row["method"] == method
                    ],
                    key=lambda row: row["tokens"],
                )
                if values:
                    axis.step(
                        [row["tokens"] for row in values],
                        [100 * row[field] / row["attempted"] for row in values],
                        where="post",
                        color=COLOR[method],
                        linestyle="-" if seed == 2026 else "--",
                        label=f"{method.replace('Aprime', 'A′')} · {seed}",
                    )
        axis.set(title=label, xlabel="Cumulative sampled tokens", ylim=(0, 100))
        axis.yaxis.set_major_formatter(PercentFormatter())
    axes[0].set_ylabel("Attempted episodes with a verified state")
    axes[1].legend(frameon=False)
    save(fig, root, "03-anytime-repair")


def training_and_behavior(stats: dict, root: Path) -> None:
    curves = stats.get("training_curves", [])
    if curves:
        fig, ax = plt.subplots(figsize=(6.5, 3.7), layout="constrained")
        for method, color in COLOR.items():
            for seed in (2026, 2027):
                rows = [
                    row
                    for row in curves
                    if row["method"] == method
                    and row["training_seed"] == seed
                    and row["h200_hours"] is not None
                ]
                if rows:
                    ax.plot(
                        [row["h200_hours"] for row in rows],
                        [100 * row["rate"] for row in rows],
                        marker="o",
                        ms=4,
                        linestyle="-" if seed == 2026 else "--",
                        label=f"{method.replace('Aprime', 'A′')} · {seed}",
                        color=color,
                    )
        ax.set(xlabel="Cumulative training H200-hours", ylabel="Development repairs", ylim=(0, 100))
        ax.yaxis.set_major_formatter(PercentFormatter())
        if ax.lines:
            ax.legend(frameon=False, ncols=2)
        save(fig, root, "06-development-training-cost")
    rows = [
        row
        for row in stats.get("behavior", [])
        if row["budget"] == "generous"
        and row["dataset"] == "primary_final"
        and row["inference_seed"] is None
        and row["method"] in COLOR
    ]
    if rows:
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), layout="constrained")
        for ax, metric, title in zip(
            axes,
            ("first_correct_tokens", "post_correct_tokens"),
            ("Tokens until first correct repair", "Tokens after first correct repair"),
            strict=True,
        ):
            series = [row for row in rows if row["metric"] == metric and row["observed"]]
            for i, row in enumerate(series):
                ax.barh(i, row["median"], color=COLOR[row["method"]])
            ax.set(
                yticks=range(len(series)),
                yticklabels=[
                    f"{row['method']} · {row['training_seed']} (n={row['observed']})"
                    for row in series
                ],
                xlabel=title,
            )
        save(fig, root, "04-repair-timing")


def gating_and_transfer(stats: dict, root: Path) -> None:
    import statistics

    rows = [row for row in primary_cells(stats) if row["budget"] == "original"]
    if any(row["method"] == "Aprime" for row in rows):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.7), layout="constrained")
        for i, (method, color) in enumerate(COLOR.items()):
            for seed, offset in ((2026, -0.12), (2027, 0.12)):
                value = next(
                    (
                        row["accuracy"]
                        for row in rows
                        if row["method"] == method and row["training_seed"] == seed
                    ),
                    None,
                )
                ratios = [
                    row["weighted_opsd_to_rl"]
                    for row in stats["training_strengths"]
                    if row["method"] == method
                    and row["training_seed"] == seed
                    and row["weighted_opsd_to_rl"] is not None
                ]
                if value is not None:
                    axes[0].scatter(i + offset, 100 * value, color=color)
                if ratios:
                    axes[1].scatter(i + offset, statistics.median(ratios), color=color)
        for ax in axes:
            ax.set(xticks=range(len(COLOR)), xticklabels=[x.replace("Aprime", "A′") for x in COLOR])
        axes[0].set_ylabel("Original-budget verified repairs")
        axes[0].yaxis.set_major_formatter(PercentFormatter())
        axes[1].set_ylabel("Median weighted OPSD-to-RL norm")
        fig.suptitle("Training seed 2026 (left) and 2027 (right)")
        save(fig, root, "05-strength-matched-ablation")

    rows = [
        row
        for row in stats["cells"]
        if row["dataset"] in {"primary_final", "ood_source", "ood_complexity"}
        and row["budget"] == "generous"
        and row["inference_seed"] is None
        and row["method"] in {"Control", "B"}
    ]
    if not any(row["dataset"] != "primary_final" for row in rows):
        return
    datasets = {
        "primary_final": "Primary",
        "ood_source": "Source transfer",
        "ood_complexity": "Two-bug repair",
    }
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for ax, method in zip(axes, ("Control", "B"), strict=True):
        for row in rows:
            if row["method"] != method:
                continue
            index = list(datasets).index(row["dataset"])
            offset = -0.09 if row["training_seed"] == 2026 else 0.09
            ax.scatter(index + offset, 100 * row["accuracy"], color=COLOR[method])
        ax.set(
            title=method,
            xticks=range(len(datasets)),
            xticklabels=list(datasets.values()),
            ylim=(0, 100),
            xlim=(-0.4, 2.4),
        )
        ax.yaxis.set_major_formatter(PercentFormatter())
    axes[0].set_ylabel("Verified repairs under Generous")
    fig.suptitle("Training seed 2026 (left) and 2027 (right)")
    save(fig, root, "08-transfer-by-repair-complexity")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.alpha": 0.18,
            "pdf.fonttype": 42,
        }
    )
    stats = read_json(args.statistics)
    accuracy_and_cost(stats, args.output)
    anytime(stats, args.output)
    training_and_behavior(stats, args.output)
    gating_and_transfer(stats, args.output)


if __name__ == "__main__":
    main()
