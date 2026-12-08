"""Create vector and raster research figures from aggregate refinement records."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from analyze_task22 import COLORS, framework
from matplotlib.lines import Line2D

from selfplay_opsd.core import read_json

METHODS = ("Initial", "Control", "A", "B", "Aprime", "C", "D")
COLORS = COLORS | {"Aprime": "#78528c"}
MARKERS = ("o", "^", "s", "D", "P")
NAMES = {
    "Aprime": "A′",
    "fresh_single": "Fresh single bug",
    "fresh_cross_source": "Fresh cross-source",
    "fresh_multiple": "Fresh two bug",
    "primary_final": "Primary single bug",
    "ood_complexity": "Earlier two-bug panel",
}


def name(text: str) -> str:
    return NAMES.get(text, text)


def save(fig, output: Path, filename: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(output / f"{filename}.{ext}", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main_accuracy(report: dict, output: Path) -> None:
    panel = [
        row
        for row in report["cells"]
        if (row["dataset"], row["budget"], row["inference_seed"])
        == ("primary_final", "original", None)
    ]
    if not panel:
        return
    fig, (accuracy, contrast) = plt.subplots(1, 2, figsize=(11.3, 4.0), layout="constrained")
    available = [method for method in METHODS if any(r["method"] == method for r in panel)]
    for index, method in enumerate(available):
        rows = sorted(
            (row for row in panel if row["method"] == method), key=lambda row: row["training_seed"]
        )
        for row in rows:
            seed = row["training_seed"] - 2026
            accuracy.scatter(
                index + (seed - 2) * 0.075,
                100 * row["accuracy"],
                marker=MARKERS[seed],
                color=COLORS[method],
                s=35,
                zorder=3,
            )
        accuracy.hlines(
            100 * mean(row["accuracy"] for row in rows),
            index - 0.25,
            index + 0.25,
            color=COLORS[method],
            linewidth=2,
        )
    accuracy.set(
        xticks=range(len(available)),
        xticklabels=list(map(name, available)),
        ylabel="Verified repair (%)",
        title="Original budget · 64 primary tasks",
    )
    accuracy.legend(
        handles=[
            Line2D([], [], marker=MARKERS[seed - 2026], color=".35", linestyle="", label=str(seed))
            for seed in sorted({r["training_seed"] for r in panel})
        ],
        frameon=False,
        ncols=3,
        loc="best",
    )
    rows = [
        r
        for r in report["contrasts"]
        if (r["dataset"], r["budget"], r["inference_seed"], r["metric"])
        == ("primary_final", "original", None, "success")
    ]
    for i, row in enumerate(rows):
        estimate = row["difference"] * 100
        bounds = row["conditional_family_ci95"]
        contrast.hlines(i, *(value * 100 for value in bounds), color="#167367", linewidth=2)
        seed_ci = row["seed_t_ci95"]
        if seed_ci:
            contrast.hlines(
                i + 0.16,
                *(value * 100 for value in seed_ci),
                color=".45",
                linestyle=":",
                linewidth=1.3,
            )
        contrast.scatter(
            [100 * value for value in row["seed_differences"].values()],
            [i] * len(row["training_seeds"]),
            s=17,
            color="#4896a3",
            zorder=3,
        )
        contrast.plot(estimate, i, "|", color="#123f3a", ms=10, mew=2)
    contrast.axvline(0, linestyle="--", linewidth=0.8, color=".5")
    contrast.set(
        yticks=range(len(rows)),
        yticklabels=[f"{name(r['after'])} − {name(r['before'])}" for r in rows],
        xlabel="Paired change (percentage points)",
        title="Solid family interval · dotted seed interval",
    )
    contrast.invert_yaxis()
    save(fig, output, "02-multi-seed-results")


def learning(report: dict, output: Path, *, extended: bool = False) -> None:
    rows = report.get("curves", [])
    if extended:
        if not any(row["episodes"] == 1024 for row in rows):
            return
    else:
        rows = [row for row in rows if row["episodes"] <= 512]
    if not rows:
        return
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.4), layout="constrained")
    for ax, (key, label) in zip(
        axes.flat,
        (
            ("episodes", "Attempted student episodes"),
            ("steps", "AdamW steps"),
            ("student_tokens", "Student-generated tokens"),
            ("h200_hours", "Allocated H200-hours"),
        ),
        strict=True,
    ):
        for method in METHODS[1:]:
            local = [r for r in rows if r["method"] == method and r[key] is not None]
            if not local:
                continue
            for seed in sorted({row["training_seed"] for row in local}):
                curve = sorted(
                    (row for row in local if row["training_seed"] == seed),
                    key=lambda r: r["episodes"],
                )
                ax.plot(
                    [r[key] for r in curve],
                    [100 * r["rate"] for r in curve],
                    color=COLORS[method],
                    alpha=0.32,
                    linewidth=1,
                )
            milestones = defaultdict(list)
            for row in local:
                milestones[row["episodes"]].append(row)
            points = sorted(milestones.items())
            ax.plot(
                [mean(r[key] for r in group) for _, group in points],
                [100 * mean(r["rate"] for r in group) for _, group in points],
                color=COLORS[method],
                marker=".",
                linewidth=1.3,
                label=name(method),
            )
        ax.set(xlabel=label, ylabel="Development repair (%)")
        if key == "student_tokens":
            ax.ticklabel_format(style="sci", axis="x", scilimits=(6, 6))
    axes[0, 0].legend(frameon=False, ncols=3)
    save(fig, output, "08-longer-horizon" if extended else "03-learning-efficiency")


def inference(report: dict, output: Path) -> None:
    panel = [
        row
        for row in report["cells"]
        if row["dataset"] == "primary_final"
        and row["inference_seed"] is None
        and row["method"] in {"Control", "A", "B", "Aprime"}
        and row["budget"] in {"original", "generous"}
    ]
    if not panel:
        return
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.5), layout="constrained")
    for row in panel:
        cost = row["cost_per_verified"]
        fields = (
            row["distributions"]["all"]["tokens"]["mean"],
            cost["tokens"]["per_verified"],
            cost["episode_seconds"]["per_verified"],
        )
        for ax, x in zip(axes, fields, strict=True):
            if x is not None:
                ax.scatter(
                    x,
                    100 * row["accuracy"],
                    color=COLORS[row["method"]],
                    marker="o" if row["budget"] == "original" else "^",
                    s=36,
                    alpha=0.85,
                )
    for ax, label in zip(
        axes,
        (
            "Generated tokens per attempt",
            "Generated tokens per verified repair",
            "Measured seconds per verified repair",
        ),
        strict=True,
    ):
        ax.set(xlabel=label, ylabel="Verified repair (%)")
    axes[0].legend(
        handles=[
            Line2D([], [], marker="s", color=COLORS[method], linestyle="", label=name(method))
            for method in ("Control", "A", "B", "Aprime")
        ],
        frameon=False,
        ncols=2,
    )
    axes[-1].legend(
        handles=[
            Line2D([], [], marker=marker, color=".35", linestyle="", label=label)
            for marker, label in (("o", "Original"), ("^", "Generous"))
        ],
        frameon=False,
    )
    save(fig, output, "04-accuracy-compute")


def generalization_panel(cells: list[dict], cohort: str) -> list[dict]:
    # Exclude the smaller historical decoding-replication panels.
    decode = None if cohort in {"primary_final", "ood_complexity"} else 26001
    pool = [
        row
        for row in cells
        if (row["dataset"], row["budget"], row["inference_seed"]) == (cohort, "original", decode)
    ]
    identities = [(row["method"], row["training_seed"]) for row in pool]
    if len(identities) != len(set(identities)):
        raise ValueError("Generalization panel contains duplicate method and seed cells")
    return pool


def generalization(report: dict, output: Path) -> None:
    cohorts = (
        "primary_final",
        "fresh_single",
        "fresh_cross_source",
        "ood_complexity",
        "fresh_multiple",
    )
    if not any(r["dataset"] in cohorts[1:] for r in report["cells"]):
        return
    fig, axes = plt.subplots(1, len(cohorts), sharey=True, figsize=(15, 3.6), layout="constrained")
    for cohort, ax in zip(cohorts, axes, strict=True):
        pool = generalization_panel(report["cells"], cohort)
        methods = METHODS[1:5]
        seed_sets = [
            {r["training_seed"] for r in pool if r["method"] == method} for method in methods
        ]
        matched = set.intersection(*seed_sets) if seed_sets else set()
        for index, method in enumerate(methods):
            values = [
                100 * r["accuracy"]
                for r in pool
                if r["method"] == method and r["training_seed"] in matched
            ]
            if values:
                ax.plot([index] * len(values), values, "o", color=COLORS[method], alpha=0.6)
                ax.hlines(
                    mean(values), index - 0.22, index + 0.22, color=COLORS[method], linewidth=2
                )
        n = next((r["attempted"] for r in pool), 0)
        ax.set(
            title=f"{name(cohort)}\n{n} tasks · {len(matched)} matched seeds",
            xticks=range(len(methods)),
            xticklabels=list(map(name, methods)),
        )
        if not matched:
            ax.text(
                0.5,
                0.5,
                "Panel incomplete" if n else "No evaluation cells",
                ha="center",
                transform=ax.transAxes,
                color=".4",
            )
    axes[0].set_ylabel("Verified repair (%)")
    save(fig, output, "06-independent-generalization")


def gates(records: list[dict], output: Path) -> None:
    groups = defaultdict(list)
    direction = defaultdict(list)
    for record in records:
        rows = record["rows"]
        for row in rows:
            for variant in row["variants"]:
                groups[variant["variant"]].append(variant["auxiliary_norm"])
                if variant["optimizer_cosine_to_gating"] is not None:
                    direction[variant["variant"]].append(variant["optimizer_cosine_to_gating"])
    if not groups:
        return
    fig, (ax, update) = plt.subplots(1, 2, figsize=(11, 3.8), layout="constrained")
    fig.suptitle(f"Local replay · {sum(len(record['rows']) for record in records)} groups")
    names = list(groups)
    tick = [v.replace("_", " ") for v in names]
    ax.boxplot([groups[v] for v in names], tick_labels=tick)
    update.boxplot([direction[v] for v in names], tick_labels=tick)
    ax.set_ylabel("Weighted auxiliary gradient norm")
    update.set_ylabel("AdamW displacement cosine to gating")
    for panel in (ax, update):
        panel.tick_params(axis="x", labelrotation=23)
    save(fig, output, "05-gating-and-attenuation")


def utility(data: dict, output: Path) -> None:
    candidates = data.get("candidates", [])
    if not candidates:
        return
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.4), layout="constrained")
    labels = ("all_failed", "mixed", "all_succeeded")
    for i, arm in enumerate(("C", "D")):
        for j, cat in enumerate(labels):
            rows = [r for r in candidates if r["category"] == cat]
            if rows:
                axes[0, 0].bar(
                    j + i * 0.28,
                    mean(not row[arm + "_near_zero"] for row in rows),
                    width=0.25,
                    color=COLORS[arm],
                    label=arm if j == 0 else None,
                )
        axes[0, 1].scatter(
            [r[arm] for r in candidates],
            [r["utility"] for r in candidates],
            color=COLORS[arm],
            s=16,
            alpha=0.55,
            label=arm,
        )
        snapshots = [r for r in data["snapshots"] if r["scores"][arm]["spearman"] is not None]
        axes[1, 0].scatter(
            [f"{r['seed']}/{r['exposure']}" for r in snapshots],
            [r["scores"][arm]["spearman"] for r in snapshots],
            color=COLORS[arm],
            label=arm,
        )
        axes[1, 1].plot(
            [f"{r['seed']}/{r['exposure']}" for r in snapshots],
            [r["scores"][arm]["top_minus_random"] for r in snapshots],
            "o",
            color=COLORS[arm],
            label=arm,
        )
    axes[0, 0].set(
        xticks=[i + 0.14 for i in range(3)],
        xticklabels=[v.replace("_", " ") for v in labels],
        ylabel="Candidate fraction",
        title="Nonzero alignment direction",
    )
    axes[0, 1].set(xlabel="Executed proposer reward", ylabel="Independent CE gain")
    axes[1, 0].set(xlabel="Training seed / attempted episodes", ylabel="Spearman rank correlation")
    axes[1, 1].set(xlabel="Training seed / attempted episodes", ylabel="Top minus random CE gain")
    for ax in axes.flat:
        ax.legend(frameon=False)
    save(fig, output, "07-gradient-density-and-utility")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("statistics", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gates", type=Path)
    parser.add_argument("--utility", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"axes.spines.top": False, "axes.spines.right": False, "font.size": 9, "pdf.fonttype": 42}
    )
    report = read_json(args.statistics)
    framework(args.output, matched_study=True)
    main_accuracy(report, args.output)
    learning(report, args.output)
    learning(report, args.output, extended=True)
    inference(report, args.output)
    generalization(report, args.output)
    if args.gates:
        gates(
            [read_json(path) for path in sorted(args.gates.glob("*/complete-gates.json"))],
            args.output,
        )
    if args.utility and args.utility.is_file():
        utility(read_json(args.utility), args.output)


if __name__ == "__main__":
    main()
